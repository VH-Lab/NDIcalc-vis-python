"""vis.revcorr - reverse correlation with Hartley stimuli.

MATLAB equivalent: ``+vis/+revcorr``
"""

from .display import peak_time_profile, rotate_sta, stim_plot, test
from .reconstruction import (
    calculateHartleyResponse,
    generate_STA,
    get_frames,
    get_t0,
    hartley_stimulus_resampled_time,
    json_file_processor,
    recover_sta,
    setRF,
    sta_pipeline,
)
from .significance import (
    calc_significance,
    get_cdf_val,
    get_cmap,
    get_sigma,
    rescale_p_image,
)

__all__ = [
    "calc_significance",
    "calculateHartleyResponse",
    "generate_STA",
    "get_cdf_val",
    "get_cmap",
    "get_frames",
    "get_sigma",
    "get_t0",
    "hartley_stimulus_resampled_time",
    "json_file_processor",
    "peak_time_profile",
    "recover_sta",
    "rescale_p_image",
    "rotate_sta",
    "setRF",
    "sta_pipeline",
    "stim_plot",
    "test",
]
