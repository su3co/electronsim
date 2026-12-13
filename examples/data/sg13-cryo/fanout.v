// A registered enable drives one mask gate for each independent data bit.
module fanout(input clk, input enable, input [255:0] data, output reg [255:0] masked);
  reg active;
  always @(posedge clk) begin
    active <= enable;
    masked <= data & {256{active}};
  end
endmodule
