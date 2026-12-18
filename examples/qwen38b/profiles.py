"""Opt-in vLLM-Ascend runtime overrides for the single-request BF16 replay."""


def profile(name):
    # Mode 1 leaves BF16 linear weights in ND. Mode 2 also converts BF16 to NZ.
    if name == "nz":
        return {"additional_config": {"weight_nz_mode": 2}}
    if name == "paged":
        # The Ascend PA selector requires FULL_DECODE_ONLY and the decode shape.
        return {
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "additional_config": {"pa_shape_list": [1]},
        }
    if name == "decode":
        return {"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}
    if name == "static":
        return {
            "additional_config": {
                "ascend_compilation_config": {
                    "enable_npugraph_ex": True,
                    "enable_static_kernel": True,
                    "enable_super_kernel": True,
                }
            }
        }
    if name == "decode-static":
        return {**profile("decode"), **profile("static")}
    raise ValueError(f"unknown replay profile {name!r}")
