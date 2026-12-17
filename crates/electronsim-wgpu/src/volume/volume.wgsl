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
    let slot=i%FACTOR_PAGE_SIZE;
    switch i/FACTOR_PAGE_SIZE {
        // READ_PAGES
        default: {return lu[slot];}
    }
}
fn set_lu(i:u32,value:f64) {
    let slot=i%FACTOR_PAGE_SIZE;
    switch i/FACTOR_PAGE_SIZE {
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
            let slot=diag+i-k;
            let m=get_lu(slot)/pivot;
            set_lu(slot,m);
            for(var j=1u;j<=min(bw,size-1u-k);j++) {let step=j*(stride-1u);set_lu(slot+step,get_lu(slot+step)-m*get_lu(diag+step));}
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
// Bring the active triangular wavefront into shared memory. Nearby lanes
// fetch consecutive entries of an LU column. Longer bands use the same
// column ordering with global storage for the work vector.
var<workgroup> window:array<f64,1024>;
@compute @workgroup_size(64)
fn substitute(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let b=select(id.x,p.patches,p.mode==1u);
    let size=desc(b,1u);let bw=desc(b,2u);let base=desc(b,3u);let stride=2u*bw+1u;
    let vecbase=select(3u*p.n,p.n,p.mode==2u)+desc(b,0u);
    if stopped() || p.first>=size {return;}
    if bw>=15u && bw<=512u && size>=32u {block_substitution(lane,size,bw,base,vecbase);return;}
    let end=min(p.last,size);
    let limit=end+min(size-end,bw);
    let fits_window=limit-p.first<=1024u;
    let reverse=p.k==1u;
    if fits_window {
        for(var t=p.first+lane;t<limit;t+=64u) {
            window[t-p.first]=v[vecbase+select(t,size-1u-t,reverse)];
        }
        workgroupBarrier();
    }
    for(var t=p.first;t<end;t++) {
        let k=select(t,size-1u-t,reverse);
        let diag=base+k*stride+bw;
        if fits_window {
            if reverse && lane==0u {window[t-p.first]/=get_lu(diag);}
            workgroupBarrier();
            let pivot=window[t-p.first];
            for(var d=lane+1u;d<=min(bw,size-1u-t);d+=64u) {
                window[t+d-p.first]-=pivot*get_lu(select(diag+d,diag-d,reverse));
            }
            workgroupBarrier();
        } else {
            if reverse && lane==0u {v[vecbase+k]/=get_lu(diag);}
            storageBarrier();
            let pivot=v[vecbase+k];
            for(var d=lane+1u;d<=min(bw,size-1u-t);d+=64u) {
                let i=select(k+d,k-d,reverse);
                v[vecbase+i]-=pivot*get_lu(select(diag+d,diag-d,reverse));
            }
            storageBarrier();
        }
    }
    if fits_window {
        for(var t=p.first+lane;t<limit;t+=64u) {
            v[vecbase+select(t,size-1u-t,reverse)]=window[t-p.first];
        }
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
// Two classical Gram-Schmidt passes. Each dot is partitioned across
// workgroups. Only its partial sums and the small Hessenberg column
// are shared between dispatches.
const DOT=1187u;
const UPDATED=1219u;
const NORM=1220u;
const PART=1221u;
fn work_value(i:u32)->f64 {
    if p.mode==0u {return v[3u*p.n+i]+v[4u*p.n+idx[idx[4]+i]];}
    return v[3u*p.n+i];
}

@compute @workgroup_size(128)
fn partial_dot(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let col=id.y;
    if stopped() || col>p.k {return;}
    var acc=0.0lf;
    for(var i=128u*id.x+lane;i<p.n;i+=128u*p.last) {
        acc+=q[col*p.n+i]*work_value(i);
    }
    let sum=reduce_sum(acc,lane);
    if lane==0u {h[PART+col*p.last+id.x]=sum;}
}

@compute @workgroup_size(128)
fn finish_dot(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let col=id.x;
    if stopped() || col>p.k {return;}
    var acc=0.0lf;
    for(var i=lane;i<p.last;i+=128u) {acc+=h[PART+col*p.last+i];}
    let sum=reduce_sum(acc,lane);
    if lane==0u {
        h[DOT+col]=sum;
        let slot=33u*p.k+col;
        if p.mode==0u {h[slot]=sum;} else {h[slot]+=sum;}
    }
}

@compute @workgroup_size(128)
fn project(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    if stopped() {return;}
    var ss=0.0lf;
    for(var i=128u*id.x+lane;i<p.n;i+=128u*p.last) {
        var x=work_value(i);
        if p.k!=32u {
            for(var j=0u;j<=p.k;j++) {x-=h[DOT+j]*q[j*p.n+i];}
        }
        v[3u*p.n+i]=x;
        ss+=x*x;
    }
    if p.k==32u || p.mode==1u {
        let sum=reduce_sum(ss,lane);
        if lane==0u {h[PART+32u*p.last+id.x]=sum;}
    }
}

@compute @workgroup_size(128)
fn rotate(@builtin(local_invocation_index) lane:u32) {
    if stopped(){return;}
    let k=p.k;
    var ss=0.0lf;
    for(var i=lane;i<p.last;i+=128u) {ss+=h[PART+32u*p.last+i];}
    let norm=sqrt(reduce_sum(ss,lane));
    if lane==0u {
        h[NORM]=norm;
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
                h[UPDATED]=f64(1u+p.first*33u+k);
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
}

@compute @workgroup_size(128)
fn publish_column(@builtin(global_invocation_id) id:vec3<u32>) {
    let i=id.x;
    let k=p.k;
    if i>=p.n {return;}
    // A convergence decision belongs to this column only. Later empty
    // columns in the final restart must not add the same correction twice.
    let update=h[UPDATED]==f64(1u+p.first*33u+k);
    if stopped() && !update {return;}
    let column=select(k+1u,0u,k==32u);
    let norm=h[NORM];
    q[column*p.n+i]=select(0.0lf,v[3u*p.n+i]/norm,norm>0.0lf);
    if update {
        var dx=0.0lf;
        for(var j=0u;j<=k;j++){dx+=q[j*p.n+i]*h[Y+j];}
        v[p.n+i]+=dx;
    }
}

// One indirect argument triple for the grid, fields, patches and scalar.
// A completed solve makes all subsequent restart dispatches empty.
@compute @workgroup_size(1)
fn schedule(){
    if stopped(){for(var j=0u;j<39u;j++){atomicStore(&ctl[1u+3u*j],0u);}}
}

// A direct volume matrix is one long band. Eliminate a diagonal tile,
// solve its two adjacent panels, then update the trailing band with many
// workgroups. Tile x indexes a row, the contiguous direction in storage.
const TILE=16u;
var<workgroup> left_tile:array<f64,256>;
var<workgroup> right_tile:array<f64,256>;
fn band_slot(row:u32,col:u32,size:u32,bw:u32)->u32 {
    if row>=size || col>=size || max(row,col)-min(row,col)>bw {return 0xffffffffu;}
    return col*(2u*bw+1u)+bw+row-col;
}
fn band_value(row:u32,col:u32,size:u32,bw:u32)->f64 {
    let slot=band_slot(row,col,size,bw);
    if slot==0xffffffffu {return 0.0lf;}
    return get_lu(slot);
}
@compute @workgroup_size(16,16)
fn diagonal_tile(@builtin(local_invocation_id) lane:vec3<u32>) {
    let size=p.n;let bw=desc(0u,2u);
    let r=lane.x;let c=lane.y;let cell=r+TILE*c;
    let i=p.first+r;let j=p.first+c;
    left_tile[cell]=band_value(i,j,size,bw);
    if i>=size && i==j {left_tile[cell]=1.0lf;}
    workgroupBarrier();
    for(var k=0u;k<TILE;k++) {
        let pivot=left_tile[k+TILE*k];
        if cell==0u && (pivot==0.0lf || bad(pivot)) {atomicStore(&ctl[0],2u);}
        if c==k && r>k {left_tile[cell]/=pivot;}
        workgroupBarrier();
        if r>k && c>k {left_tile[cell]-=left_tile[r+TILE*k]*left_tile[k+TILE*c];}
        workgroupBarrier();
    }
    let slot=band_slot(i,j,size,bw);
    if slot!=0xffffffffu {set_lu(slot,left_tile[cell]);}
}

@compute @workgroup_size(16,16)
fn panel_tiles(@builtin(workgroup_id) gid:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>) {
    let bw=desc(0u,2u);
    let lower=gid.x>=p.last;
    let start=p.first+TILE*(1u+gid.x%p.last);
    let r=lane.x;let c=lane.y;let cell=r+TILE*c;
    let i=select(p.first,start,lower)+r;
    let j=select(start,p.first,lower)+c;
    left_tile[cell]=band_value(p.first+r,p.first+c,p.n,bw);
    right_tile[cell]=band_value(i,j,p.n,bw);
    workgroupBarrier();
    for(var k=0u;k<TILE;k++) {
        if lower {
            if c==k {right_tile[cell]/=left_tile[k+TILE*k];}
            workgroupBarrier();
            if c>k {right_tile[cell]-=right_tile[r+TILE*k]*left_tile[k+TILE*c];}
        } else if r>k {
            right_tile[cell]-=left_tile[r+TILE*k]*right_tile[k+TILE*c];
        }
        workgroupBarrier();
    }
    let slot=band_slot(i,j,p.n,bw);
    if slot!=0xffffffffu {set_lu(slot,right_tile[cell]);}
}

@compute @workgroup_size(16,16)
fn trailing_tiles(@builtin(workgroup_id) gid:vec3<u32>,@builtin(num_workgroups) dims:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>) {
    let block=gid.x+gid.y*dims.x;
    if block>=p.last*p.last {return;}
    let bw=desc(0u,2u);
    let i=p.first+(1u+block%p.last)*TILE+lane.x;
    let j=p.first+(1u+block/p.last)*TILE+lane.y;
    let cell=lane.x+TILE*lane.y;
    left_tile[cell]=band_value(i,p.first+lane.y,p.n,bw);
    right_tile[cell]=band_value(p.first+lane.x,j,p.n,bw);
    workgroupBarrier();
    let slot=band_slot(i,j,p.n,bw);
    if slot!=0xffffffffu {
        var value=get_lu(slot);
        for(var k=0u;k<TILE;k++) {value-=left_tile[lane.x+TILE*k]*right_tile[k+TILE*lane.y];}
        set_lu(slot,value);
    }
}

// Invert only the small diagonal triangular blocks after factorization.
// Off-block L and U remain in the original band. The inverse of unit L
// has an implicit unit diagonal, so both inverses fit in the same slots.
@compute @workgroup_size(16)
fn invert_diagonal(@builtin(workgroup_id) id:vec3<u32>,@builtin(num_workgroups) dims:vec3<u32>,@builtin(local_invocation_index) col:u32) {
    let tile=id.x+id.y*dims.x;
    if tile>=p.last {return;}
    let b=idx[idx[7]+2u*tile];let first=idx[idx[7]+2u*tile+1u];
    let size=desc(b,1u);let bw=desc(b,2u);let base=desc(b,3u);let stride=2u*bw+1u;
    if first>=size || bw<15u || bw>512u || size<32u {return;}
    let length=min(16u,size-first);
    for(var i=0u;i<length;i++) {
        var value=0.0lf;
        if col<length {value=get_lu(base+(first+col)*stride+bw+i-col);}
        left_tile[i+16u*col]=value;
    }
    workgroupBarrier();
    // Each lane solves the two triangular equations for one unit column.
    var lo:array<f64,16>;var hi:array<f64,16>;
    for(var k=0u;k<length;k++){
        var x=select(0.0lf,1.0lf,k==col);
        for(var j=0u;j<k;j++) {x-=left_tile[k+16u*j]*lo[j];}
        lo[k]=x;
        let i=length-1u-k;
        var y=select(0.0lf,1.0lf,i==col);
        for(var j=i+1u;j<length;j++) {y-=left_tile[i+16u*j]*hi[j];}
        hi[i]=y/left_tile[i+16u*i];
    }
    if col<length {
        for(var i=0u;i<length;i++) {set_lu(base+(first+col)*stride+bw+i-col,select(hi[i],lo[i],i>col));}
    }
}

// Apply a diagonal inverse in parallel, then update its adjacent band.
// Reverse substitution pads the last tile at the high end of the matrix;
// the same 512-entry ranges can therefore be used in both directions.
fn block_substitution(lane:u32,size:u32,bw:u32,base:u32,vecbase:u32) {
    let stride=2u*bw+1u;
    let reverse=p.k==1u;
    let pad=select(0u,(16u-size%16u)%16u,reverse);
    let stop=size+pad;
    let end=min(p.last,stop);
    let limit=min(stop,end+bw);
    for(var t=p.first+lane;t<limit;t+=64u) {
        if t>=pad {window[t-p.first]=v[vecbase+select(t,stop-1u-t,reverse)];}
    }
    workgroupBarrier();
    for(var block=p.first;block<end;block+=16u) {
        let low=max(block,pad);let high=min(block+16u,stop);
        let t=low+lane;
        var x=0.0lf;
        if t<high {
            let i=select(t,stop-1u-t,reverse);
            for(var j=low;j<=t;j++) {
                let c=select(j,stop-1u-j,reverse);
                let a=select(get_lu(base+c*stride+bw+i-c),1.0lf,!reverse && t==j);
                x+=a*window[j-p.first];
            }
        }
        workgroupBarrier();
        if t<high {window[t-p.first]=x;}
        workgroupBarrier();
        for(var row=high+lane;row<min(limit,high+bw);row+=64u) {
            let i=select(row,stop-1u-row,reverse);
            var y=window[row-p.first];
            for(var j=max(low,row-min(row,bw));j<high;j++) {
                let c=select(j,stop-1u-j,reverse);
                y-=get_lu(base+c*stride+bw+i-c)*window[j-p.first];
            }
            window[row-p.first]=y;
        }
        workgroupBarrier();
    }
    for(var t=p.first+lane;t<limit;t+=64u) {
        if t>=pad {v[vecbase+select(t,stop-1u-t,reverse)]=window[t-p.first];}
    }
}

// On large-binding adapters every admitted frontal plan fits in the
// first factor buffer. Let those kernels use a single storage access.
fn front_lu(i:u32)->f64 {
    if FRONT_IN_ONE_PAGE || i<FACTOR_PAGE_SIZE {return lu[i];}
    return get_lu(i);
}
fn write_front_lu(i:u32,x:f64) {
    if FRONT_IN_ONE_PAGE || i<FACTOR_PAGE_SIZE {lu[i]=x;} else {set_lu(i,x);}
}
fn front_desc(id:u32)->u32 {return idx[7]+8u*id;}
fn front_read(base:u32,size:u32,slot:u32)->f64 {
    if size<=32u {return window[slot];}
    return front_lu(base+slot);
}
fn front_write(base:u32,size:u32,slot:u32,x:f64) {
    if size<=32u {window[slot]=x;} else {write_front_lu(base+slot,x);}
}
fn front_barrier(size:u32) {
    if size<=32u {workgroupBarrier();} else {storageBarrier();}
}

@compute @workgroup_size(16,16)
fn front_assemble(@builtin(workgroup_id) id:vec3<u32>,@builtin(num_workgroups) dims:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>) {
    let tile=id.x+id.y*dims.x;
    if tile>=p.last {return;}
    let spec=p.first+3u*tile;
    let d=front_desc(idx[spec]);let size=idx[d+1u];
    let r=idx[spec+1u]+lane.x;let c=idx[spec+2u]+lane.y;
    if r>=size || c>=size {return;}
    let slot=idx[d]+c*size+r;
    var x=front_lu(slot);
    let kids=idx[d+5u];
    for(var k=0u;k<idx[d+6u];k++) {
        let child=front_desc(idx[kids+2u*k]);
        let cs=idx[child+1u];let cw=idx[child+2u];
        let map=idx[kids+2u*k+1u]+cs-cw;
        let i=idx[map+r];let j=idx[map+c];
        if i<cs && j<cs {x+=front_lu(idx[child]+j*cs+i);}
    }
    write_front_lu(slot,x);
}

// One group factors the diagonal (at most 16 pivots) in shared memory.
// Each remaining row of L and column of U then solves independently
// against that tile, reading and writing each global panel entry once.
fn front_panels(base:u32,size:u32,w:u32,lane:u32) {
    for(var i=lane;i<w*w;i+=128u) {window[i]=front_lu(base+(i/w)*size+i%w);}
    workgroupBarrier();
    for(var k=0u;k<w;k++) {
        let pivot=window[k*w+k];
        if lane==0u && (bad(pivot) || pivot==0.0lf) {atomicStore(&ctl[0],2u);}
        let tail=w-k-1u;
        if lane<tail {window[k*w+k+1u+lane]/=pivot;}
        workgroupBarrier();
        for(var t=lane;t<tail*tail;t+=128u) {
            let r=k+1u+t%tail;let c=k+1u+t/tail;
            window[c*w+r]-=window[k*w+r]*window[c*w+k];
        }
        workgroupBarrier();
    }
    for(var i=lane;i<w*w;i+=128u) {write_front_lu(base+(i/w)*size+i%w,window[i]);}
    for(var r=w+lane;r<size;r+=128u) {
        var lower:array<f64,16>;var upper:array<f64,16>;
        for(var k=0u;k<w;k++) {
            var a=front_lu(base+k*size+r);var b=front_lu(base+r*size+k);
            for(var j=0u;j<k;j++) {
                a-=lower[j]*window[k*w+j];
                b-=window[j*w+k]*upper[j];
            }
            lower[k]=a/window[k*w+k];upper[k]=b;
            write_front_lu(base+k*size+r,lower[k]);write_front_lu(base+r*size+k,b);
        }
    }
}

@compute @workgroup_size(128)
fn front_factor(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let d=front_desc(idx[p.first+id.x]);
    let base=idx[d];let size=idx[d+1u];let w=idx[d+2u];
    if size<=32u {
        for(var s=lane;s<size*size;s+=128u) {window[s]=front_lu(base+s);}
        workgroupBarrier();
    }
    let kids=idx[d+5u];
    for(var kid=0u;kid<select(0u,idx[d+6u],size<64u);kid++) {
        let child=front_desc(idx[kids+2u*kid]);let map=idx[kids+2u*kid+1u];
        let cb=idx[child];let cs=idx[child+1u];let cw=idx[child+2u];let tail=cs-cw;
        for(var s=lane;s<tail*tail;s+=128u) {
            let r=s%tail;let c=s/tail;
            let pos=idx[map+c]*size+idx[map+r];
            front_write(base,size,pos,front_read(base,size,pos)+front_lu(cb+(c+cw)*cs+r+cw));
        }
        front_barrier(size);
    }
    if size>=64u {
        front_panels(base,size,w,lane);
    } else {
        for(var k=0u;k<w;k++) {
            let pivot=front_read(base,size,k*size+k);
            if lane==0u && (bad(pivot) || pivot==0.0lf) {atomicStore(&ctl[0],2u);}
            let tail=size-k-1u;
            for(var i=lane;i<tail;i+=128u) {
                let slot=k*size+k+1u+i;
                front_write(base,size,slot,front_read(base,size,slot)/pivot);
            }
            front_barrier(size);
            for(var s=lane;s<tail*tail;s+=128u) {
                let r=k+1u+s%tail;let c=k+1u+s/tail;
                let value=front_read(base,size,c*size+r)-front_read(base,size,k*size+r)*front_read(base,size,c*size+k);
                front_write(base,size,c*size+r,value);
            }
            front_barrier(size);
        }
    }
    if size<=32u {
        for(var s=lane;s<size*size;s+=128u) {write_front_lu(base+s,window[s]);}
    }
    // At a Newton step the right-hand side is already available. Its
    // forward solve follows the same tree as factorization and a parent
    // can consume both results after this level completes.
    if p.mode==1u {
        storageBarrier();
        workgroupBarrier();
        front_forward(d,0u,lane,128u);
    }
}

// Form the Schur complement with each group owning one trailing tile.
@compute @workgroup_size(16,16)
fn front_update(@builtin(workgroup_id) id:vec3<u32>,@builtin(num_workgroups) dims:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>) {
    let tile=id.x+id.y*dims.x;
    if tile>=p.last {return;}
    let spec=p.first+3u*tile;
    let d=front_desc(idx[spec]);
    let base=idx[d];let size=idx[d+1u];let w=idx[d+2u];
    let r=idx[spec+1u]+lane.x;let c=idx[spec+2u]+lane.y;
    let slot=lane.x+16u*lane.y;
    if r<size && lane.y<w {left_tile[slot]=front_lu(base+lane.y*size+r);}
    if c<size && lane.x<w {right_tile[slot]=front_lu(base+c*size+lane.x);}
    workgroupBarrier();
    if r<size && c<size {
        var x=front_lu(base+c*size+r);
        for(var k=0u;k<w;k++) {x-=left_tile[lane.x+16u*k]*right_tile[k+16u*lane.y];}
        write_front_lu(base+c*size+r,x);
    }
}

// Use shared memory for the update vector whenever this front fits.
// Only the forward solution and its Schur RHS leave the workgroup.
fn rhs_get(local_rhs:bool,base:u32,i:u32)->f64 {
    if local_rhs {return window[i];}
    return v[base+i];
}
fn rhs_set(local_rhs:bool,base:u32,i:u32,x:f64) {
    if local_rhs {window[i]=x;} else {v[base+i]=x;}
}
fn rhs_barrier(local_rhs:bool) {
    if local_rhs {workgroupBarrier();} else {storageBarrier();}
}

fn front_forward(d:u32,rhs_base:u32,lane:u32,lanes:u32) {
    let base=idx[d];let size=idx[d+1u];let w=idx[d+2u];
    let first=idx[d+3u];let work=rhs_base+4u*p.n+idx[d+7u];
    let fits=size<=1024u;
    if size>=64u && fits {
        // The assembly map gives each parent row its position in every
        // child. One lane owns the sum, including for overlapping children.
        let kids=idx[d+5u];
        for(var row=lane;row<size;row+=lanes) {
            var x=0.0lf;
            if row<w {x=v[rhs_base+p.n+first+row];}
            for(var k=0u;k<idx[d+6u];k++) {
                let child=front_desc(idx[kids+2u*k]);let cs=idx[child+1u];
                let map=idx[kids+2u*k+1u]+cs-idx[child+2u];
                let i=idx[map+row];
                if i<cs {x+=v[rhs_base+4u*p.n+idx[child+7u]+i];}
            }
            window[row]=x;
        }
        workgroupBarrier();
        for(var k=0u;k<w;k++) {
            if lane>k && lane<w {window[lane]-=front_lu(base+k*size+lane)*window[k];}
            workgroupBarrier();
        }
        for(var row=lane;row<size;row+=lanes) {
            var x=window[row];
            if row>=w {for(var k=0u;k<w;k++) {x-=front_lu(base+k*size+row)*window[k];}}
            v[work+row]=x;
        }
        return;
    }
    for(var i=lane;i<size;i+=lanes) {
        var x=0.0lf;
        if i<w {x=v[rhs_base+p.n+first+i];}
        rhs_set(fits,work,i,x);
    }
    rhs_barrier(fits);
    let kids=idx[d+5u];
    for(var kid=0u;kid<idx[d+6u];kid++) {
        let child=front_desc(idx[kids+2u*kid]);let map=idx[kids+2u*kid+1u];
        let cw=idx[child+2u];let tail=idx[child+1u]-cw;let child_work=rhs_base+4u*p.n+idx[child+7u]+cw;
        for(var i=lane;i<tail;i+=lanes) {
            let row=idx[map+i];
            rhs_set(fits,work,row,rhs_get(fits,work,row)+v[child_work+i]);
        }
        rhs_barrier(fits);
    }
    for(var k=0u;k<w;k++) {
        let x=rhs_get(fits,work,k);
        for(var i=k+1u+lane;i<size;i+=lanes) {rhs_set(fits,work,i,rhs_get(fits,work,i)-front_lu(base+k*size+i)*x);}
        rhs_barrier(fits);
    }
    if fits {
        for(var i=lane;i<size;i+=lanes) {v[work+i]=window[i];}
    }
}

@compute @workgroup_size(64)
fn front_substitute(@builtin(workgroup_id) id:vec3<u32>,@builtin(num_workgroups) dims:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let block=id.x+id.y*dims.x;
    var rhs_base=0u;var node=block;
    if p.mode>0u {
        if block>=p.last*p.mode {return;}
        rhs_base=(block/p.last)*p.entries;node=block%p.last;
    }
    let d=front_desc(idx[p.first+node]);
    let base=idx[d];let size=idx[d+1u];let w=idx[d+2u];
    let first=idx[d+3u];let vars=idx[d+4u];let work=rhs_base+4u*p.n+idx[d+7u];
    let fits=size<=1024u;
    if p.k==0u {
        front_forward(d,rhs_base,lane,64u);
    } else {
        if size>=64u && fits {
            // Gather each solved ancestor once. Split each pivot row's
            // dot product over the group before solving its diagonal block.
            for(var c=w+lane;c<size;c+=64u) {window[c]=v[rhs_base+p.n+idx[vars+c]];}
            workgroupBarrier();
            let parts=64u/w;let row=lane%w;let part=lane/w;
            var dot=0.0lf;
            if part<parts {
                for(var c=w+part;c<size;c+=parts) {dot+=front_lu(base+c*size+row)*window[c];}
            }
            sums[lane]=dot;
            workgroupBarrier();
            if lane<w {
                var x=v[work+lane];
                for(var j=0u;j<parts;j++) {x-=sums[j*w+lane];}
                window[lane]=x;
            }
        } else {
            for(var i=lane;i<w;i+=64u) {
                var x=v[work+i];
                for(var c=w;c<size;c++) {x-=front_lu(base+c*size+i)*v[rhs_base+p.n+idx[vars+c]];}
                rhs_set(fits,work,i,x);
            }
        }
        rhs_barrier(fits);
        for(var j=w;j>0u;j--) {
            let k=j-1u;let x=rhs_get(fits,work,k)/front_lu(base+k*size+k);
            if lane==0u {v[rhs_base+p.n+first+k]=x;}
            for(var i=lane;i<k;i+=64u) {rhs_set(fits,work,i,rhs_get(fits,work,i)-front_lu(base+k*size+i)*x);}
            rhs_barrier(fits);
        }
    }
}
