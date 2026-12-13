// Synchronous four-bit incrementer wired as in ihp_counter.py.
module counter4(input clk, input reset_b, output q0, output q1, output q2, output q3);
  wire d0, d1, d2, d3, qn0, qn1, qn2, qn3, c2, c3;
  sg13g2_dfrbp_1 ff0 (.Q(q0), .Q_N(qn0), .CLK(clk), .D(d0), .RESET_B(reset_b));
  sg13g2_dfrbp_1 ff1 (.Q(q1), .Q_N(qn1), .CLK(clk), .D(d1), .RESET_B(reset_b));
  sg13g2_dfrbp_1 ff2 (.Q(q2), .Q_N(qn2), .CLK(clk), .D(d2), .RESET_B(reset_b));
  sg13g2_dfrbp_1 ff3 (.Q(q3), .Q_N(qn3), .CLK(clk), .D(d3), .RESET_B(reset_b));
  sg13g2_buf_1 buf0 (.X(d0), .A(qn0));
  sg13g2_xor2_1 xor1 (.X(d1), .A(q1), .B(q0));
  sg13g2_and2_1 and1 (.X(c2), .A(q0), .B(q1));
  sg13g2_xor2_1 xor2 (.X(d2), .A(q2), .B(c2));
  sg13g2_and2_1 and2 (.X(c3), .A(c2), .B(q2));
  sg13g2_xor2_1 xor3 (.X(d3), .A(q3), .B(c3));
endmodule
