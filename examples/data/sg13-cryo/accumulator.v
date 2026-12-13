// A registered sample accumulator with an enable and an asynchronous reset.
module accumulator(input clk, input reset_n, input valid,
                   input [11:0] sample, output reg [11:0] sum);
  always @(posedge clk or negedge reset_n)
    if (!reset_n)
      sum <= 12'b0;
    else if (valid)
      sum <= sum + sample;
endmodule
