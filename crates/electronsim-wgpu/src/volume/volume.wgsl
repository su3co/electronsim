// All fine vectors use patch order. One group owns a patch during elimination
// and substitution. A second band holds the Galerkin coarse matrix.
struct Params { n:u32, patches:u32, fields:u32, entries:u32, k:u32, first:u32, last:u32, mode:u32 }
var<immediate> p:Params;
@group(0) @binding(0) var<storage,read> idx:array<u32>;
@group(0) @binding(1) var<storage,read> coeff:array<f64>;
@group(0) @binding(2) var<storage,read_write> lu:array<f64>;
@group(0) @binding(3) var<storage,read_write> v:array<f64>;
@group(0) @binding(4) var<storage,read_write> q:array<f64>;
@group(0) @binding(5) var<storage,read_write> h:array<f64>;
@group(0) @binding(6) var<storage,read_write> ctl:array<atomic<u32>>;
// FACTOR_PAGES
fn get_lu(i:u32)->f64 {
    let slot=i%idx[7];
    switch i/idx[7] {
        // READ_PAGES
        default: {return lu[slot];}
    }
}
fn set_lu(i:u32,value:f64) {
    let slot=i%idx[7];
    switch i/idx[7] {
        // WRITE_PAGES
        default: {lu[slot]=value;}
    }
}
// v: b, x, A*q (or b-A*x), preconditioned work vector, coarse RHS/solution.
const CS=1056u;
const SN=1088u;
const BETA=1120u;
const Y=1153u;
const REF=1185u;
const TOTAL=1186u;
fn stopped()->bool {return atomicLoad(&ctl[0])!=0u;}
fn bad(x:f64)->bool {return !(abs(x)<=1.7976931348623157e308lf);}
fn desc(b:u32,i:u32)->u32{return idx[idx[2]+4u*b+i];}

@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) dims:vec3<u32>) {
    let i=id.x+id.y*dims.x*128u;
    if i<p.entries {
        let dest=idx[idx[3]+i];
        if dest!=0xffffffffu {set_lu(dest,coeff[i]);}
    }
}

// A row owner updates the remaining band columns after eliminating k.
// Limit a dispatch to a slice of pivots even for a single large patch.
@compute @workgroup_size(64)
fn factor(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let b=id.x;
    let size=desc(b,1u);let bw=desc(b,2u);let base=desc(b,3u);let stride=2u*bw+1u;
    for(var k=p.first;k<min(p.last,size);k++){
        let diag=base+k*stride+bw;
        let pivot=get_lu(diag);
        if lane==0u && (pivot==0.0lf || bad(pivot)) {atomicStore(&ctl[0],2u);}
        for(var i=k+1u+lane;i<min(size,k+bw+1u);i+=64u){
            let slot=base+i*stride+bw+k-i;
            let m=get_lu(slot)/pivot;
            set_lu(slot,m);
            for(var j=1u;j<=min(bw,size-1u-k);j++) {set_lu(slot+j,get_lu(slot+j)-m*get_lu(diag+j));}
        }
        storageBarrier();
    }
}

@compute @workgroup_size(128)
fn matvec(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x;
    if i>=p.n || stopped(){return;}
    var a=0.0lf;
    for(var s=idx[idx[0]+i];s<idx[idx[0]+i+1u];s++){
        let j=idx[idx[1]+s];
        if p.k==32u {a+=coeff[s]*v[p.n+j];} else {a+=coeff[s]*q[p.k*p.n+j];}
    }
    v[2u*p.n+i]=select(a,v[i]-a,p.k==32u);
}

@compute @workgroup_size(64)
fn restrict_rhs(@builtin(global_invocation_id) id:vec3<u32>) {
    let f=id.x;
    if f>=p.fields || stopped(){return;}
    var sum=0.0lf;
    for(var j=idx[idx[5]+f];j<idx[idx[5]+f+1u];j++) {sum+=v[2u*p.n+idx[idx[6]+j]];}
    v[4u*p.n+f]=sum;
}

@compute @workgroup_size(128)
fn lift(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;
    if i>=p.n || stopped(){return;}
    var sum=0.0lf;
    for(var s=idx[idx[0]+i];s<idx[idx[0]+i+1u];s++){
        sum+=coeff[s]*v[4u*p.n+idx[idx[4]+idx[idx[1]+s]]];
    }
    v[3u*p.n+i]=v[2u*p.n+i]-sum;
}

// Modes: patch work vector, coarse vector or the direct solve in x.
@compute @workgroup_size(64)
fn substitute(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let b=select(id.x,p.patches,p.mode==1u);
    let size=desc(b,1u);let bw=desc(b,2u);let base=desc(b,3u);let stride=2u*bw+1u;
    let vecbase=select(3u*p.n,p.n,p.mode==2u)+desc(b,0u);
    // The host uses indirect dispatches for completed restart cycles.
    if atomicLoad(&ctl[0])!=0u {return;}
    // k==0 selects forward, k==1 reverse substitution.
    for(var t=p.first;t<min(p.last,size);t++){
        let k=select(t,size-1u-t,p.k==1u);
        let diag=base+k*stride+bw;
        if p.k==1u {
            if lane==0u {v[vecbase+k]/=get_lu(diag);}
            storageBarrier();
        }
        let pivot=v[vecbase+k];
        for(var d=1u+lane;d<=bw;d+=64u){
            let i=select(k+d,k-d,p.k==1u);
            if i<size {v[vecbase+i]-=pivot*get_lu(base+i*stride+bw+k-i);}
        }
        storageBarrier();
    }
}

// A restart has at most 32 vectors. The dot and its following update stay
// on the device; the small Hessenberg matrix and rotations stay there too.
var<workgroup> sums:array<f64,128>;
fn reduce_sum(x:f64,lane:u32)->f64{
    sums[lane]=x;
    workgroupBarrier();
    for(var half=64u;half>0u;half/=2u){
        if lane<half {sums[lane]+=sums[lane+half];}
        workgroupBarrier();
    }
    let acc=sums[0];
    workgroupBarrier();
    return acc;
}
@compute @workgroup_size(128)
fn arnoldi(@builtin(local_invocation_index) lane:u32) {
    if stopped(){return;}
    let k=p.k;
    for(var i=lane;i<p.n;i+=128u){
        v[3u*p.n+i]+=v[4u*p.n+idx[idx[4]+i]];
    }
    storageBarrier();
    if k!=32u {
        for(var j=0u;j<=k;j++){
            var acc=0.0lf;
            for(var i=lane;i<p.n;i+=128u){acc+=q[j*p.n+i]*v[3u*p.n+i];}
            let dot=reduce_sum(acc,lane);
            if lane==0u {h[33u*k+j]=dot;}
            for(var i=lane;i<p.n;i+=128u){v[3u*p.n+i]-=dot*q[j*p.n+i];}
            storageBarrier();
        }
    }
    var ss=0.0lf;
    for(var i=lane;i<p.n;i+=128u) {let a=v[3u*p.n+i];ss+=a*a;}
    let norm=sqrt(reduce_sum(ss,lane));
    let column=select(k+1u,0u,k==32u);
    for(var i=lane;i<p.n;i+=128u){q[column*p.n+i]=select(0.0lf,v[3u*p.n+i]/norm,norm>0.0lf);}
    if lane==0u {
        if k==32u {
            h[BETA]=norm;
            if p.first==0u {h[REF]=norm;}
            if norm<=2e-11lf*h[REF] {atomicStore(&ctl[0],1u);}
            if bad(norm) {atomicStore(&ctl[0],3u);}
        } else {
            let col=33u*k;
            h[col+k+1u]=norm;
            for(var i=0u;i<k;i++){
                let a=h[col+i];let b=h[col+i+1u];
                h[col+i]=h[CS+i]*a+h[SN+i]*b;
                h[col+i+1u]= -h[SN+i]*a+h[CS+i]*b;
            }
            let diagonal=h[col+k];
            let scale=max(abs(diagonal),norm);
            let denom=scale*sqrt((diagonal/scale)*(diagonal/scale)+(norm/scale)*(norm/scale));
            let c=diagonal/denom;let s=norm/denom;
            h[col+k]=denom;h[CS+k]=c;h[SN+k]=s;
            h[BETA+k+1u]= -s*h[BETA+k];h[BETA+k]*=c;
            h[TOTAL]+=1.0lf;
            let finished=abs(h[BETA+k+1u])<=2e-11lf*h[REF];
            if finished || k==31u {
                for(var j=k+1u;j>0u;j--){
                    let i=j-1u;var a=h[BETA+i];
                    for(var l=i+1u;l<=k;l++){a-=h[33u*l+i]*h[Y+l];}
                    h[Y+i]=a/h[33u*i+i];
                }
                if finished {atomicStore(&ctl[0],1u);}
            }
            if bad(denom) || denom==0.0lf || bad(h[BETA+k+1u]) {atomicStore(&ctl[0],3u);}
        }
    }
    storageBarrier();
    if k!=32u && (atomicLoad(&ctl[0])==1u || k==31u){
        for(var i=lane;i<p.n;i+=128u){
            var dx=0.0lf;
            for(var j=0u;j<=k;j++){dx+=q[j*p.n+i]*h[Y+j];}
            v[p.n+i]+=dx;
        }
    }
}

// One indirect argument triple for the grid, fields, patches and scalar.
// A completed solve makes all subsequent restart dispatches empty.
@compute @workgroup_size(1)
fn schedule(){
    if stopped(){for(var j=0u;j<4u;j++){atomicStore(&ctl[1u+3u*j],0u);}}
}
