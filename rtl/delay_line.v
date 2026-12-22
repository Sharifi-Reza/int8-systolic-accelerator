`default_nettype none

// Delays a W-bit value by D enabled cycles. D = 0 is a plain wire.
module delay_line #(
    parameter W = 8,
    parameter D = 1
) (
    input  wire         clk,
    input  wire         rst,      // synchronous, active high
    input  wire         en,
    input  wire [W-1:0] d,
    output wire [W-1:0] q
);
    generate
        if (D == 0) begin : g_wire
            assign q = d;
            // Nothing to clock. This keeps lint quiet about the unused inputs.
            wire unused = &{1'b0, clk, rst, en};
        end else begin : g_regs
            reg [W-1:0] stage [0:D-1];
            integer k;

            always @(posedge clk) begin
                if (rst) begin
                    for (k = 0; k < D; k = k + 1)
                        stage[k] <= {W{1'b0}};
                end else if (en) begin
                    stage[0] <= d;
                    for (k = 1; k < D; k = k + 1)
                        stage[k] <= stage[k-1];
                end
            end

            assign q = stage[D-1];
        end
    endgenerate
endmodule

`default_nettype wire
