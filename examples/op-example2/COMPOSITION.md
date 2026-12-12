# Runtime graph composition

Rebuilt with Merlin `merlin.runtime.graph.assemble_regions` and `link_regions` from `receipts/6184baa/program.json`.

assemble_regions output equals the deployed program's regions: True.

Region counts: {'device': 6, 'host': 1}. Returns: ['op18_0'].

| Call | Target | Operations | Reads | Writes | Released after call |
| --- | --- | --- | --- | --- | --- |
| 0 | device | atlas.quantize_act x1 | arg6 (graph input) | op0_0, op0_1 | arg6 |
| 1 | device | atlas.qlinear x1 | op0_0, op0_1, arg2 (weight/bias b_fc1_weight_codes), arg3 (weight/bias b_fc1_weight_scale_exp), arg0 (weight/bias p_fc1_bias) | op1_0 | op0_0, op0_1, arg2, arg3, arg0 |
| 2 | device | aten.relu.default x1 | op1_0 | op3_0 | op1_0 |
| 3 | host | tensor.collapse_shape x1, arith.constant x6, tensor.empty x2, scf.for x1, tensor.expand_shape x1 | op3_0 | op14_0 | op3_0 |
| 4 | device | atlas.quantize_act x1 | op14_0 | op15_0, op15_1 | op14_0 |
| 5 | device | atlas.qlinear x1 | op15_0, op15_1, arg4 (weight/bias b_fc2_weight_codes), arg5 (weight/bias b_fc2_weight_scale_exp), arg1 (weight/bias p_fc2_bias) | op16_0 | op15_0, op15_1, arg4, arg5, arg1 |
| 6 | device | aten.relu.default x1 | op16_0 | op18_0 | op16_0 |
