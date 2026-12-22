`default_nettype none

// On-chip buffer with one read port and one write port. Read data appears one
// cycle after re, and holds until the next read.
//
// Reading and writing the same row in one cycle returns the old row. Real memory
// macros may not promise that, so accel_top.v never relies on it.
module buffer_1r1w #(
    parameter W  = 64,   // bits per row
    parameter AW = 10    // address bits; the buffer has 2^AW rows
) (
    input  wire          clk,

    input  wire          we,
    input  wire [AW-1:0] waddr,
    input  wire [W-1:0]  wdata,

    input  wire          re,
    input  wire [AW-1:0] raddr,
    output reg  [W-1:0]  rdata
);
    reg [W-1:0] mem [0:(1<<AW)-1];

    // No reset: memories do not have one.
    always @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        if (re)
            rdata <= mem[raddr];
    end
endmodule

`default_nettype wire
