# %%
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable
from niconavi_app.niconavi.type import ComputationResult
from niconavi_app.niconavi.image.type import RGBPicture
from niconavi_app.niconavi.image.tools import extract_h_map
from niconavi_app.niconavi.optics.uniaxial_plate import calc_color_chart
from niconavi_app.niconavi.retardation_normalization import (
    make_angle_retardation_estimation_function,
)
from niconavi_app.niconavi.tools.type import (
    D2FloatArray,
    D1FloatArray,
)
from niconavi_app.niconavi.optics.uniaxial_plate import (
    get_spectral_distribution,
    ColorChartInfo,
)
from niconavi_app.niconavi.optics.optical_system import (
    get_full_wave_plus_mineral_retardation_system,
)


def make_azimuth_vs_R_full_wave_color_chart(
    num_R: int,
    num_azimuth: int,
    max_R: float = 500,
    min_azimuth: float = 0,
    max_azimuth: float = 180,
    alpha: float = 1,
) -> ColorChartInfo:

    R = D1FloatArray(np.linspace(0, max_R, num_R))
    azimuth = D1FloatArray(
        np.linspace(np.radians(min_azimuth), np.radians(max_azimuth), num_azimuth)
    )

    fn = lambda w, h: get_spectral_distribution(
        get_full_wave_plus_mineral_retardation_system(R=h, azimuth=w, alpha=alpha)
    )["rgb"]

    col_chart = calc_color_chart(
        azimuth,
        R,
        fn,
    )

    col_chart["h"] = R
    col_chart["w"] = azimuth

    return col_chart


def identify_equiv(mat: D2FloatArray, a: float, b: float) -> D2FloatArray:
    """
    任意の実数を要素に含む NumPy 配列 mat の各要素 x を
    区間 [a, b) 上の代表元 ( (x - a) mod (b - a) ) + a に写す関数。

    Parameters
    ----------
    mat : np.ndarray
        任意次元の NumPy 配列（要素は実数）
    a : float
        同一視の始まりとなる実数
    b : float
        同一視の終わりとなる実数 (a < b を仮定)

    Returns
    -------
    np.ndarray
        同一視を行った結果の NumPy 配列
    """
    return D2FloatArray((mat - a) % (b - a) + a)


def get_inclination_map(
    R_map: D2FloatArray, no: float, ne: float, thickness: float
) -> D2FloatArray:
    theta_to_R, R_to_theta = make_angle_retardation_estimation_function(
        no=no, ne=ne, thickness=thickness
    )
    return D2FloatArray(np.degrees(R_to_theta(R_map)))


def make_R_map_of_full_wave_plate(
    azimuth_map: D2FloatArray,
    img: RGBPicture,
    R_vs_azimuth: ColorChartInfo,
    full_wave_plate: float = 530,
) -> D2FloatArray:

    azimuth_map_0_to_90 = np.zeros_like(azimuth_map)
    azimuth_map_0_to_90[azimuth_map <= 90] = azimuth_map[azimuth_map <= 90]
    azimuth_array_0_to_90 = R_vs_azimuth["w"][R_vs_azimuth["w"] <= 90]
    color_chart_0_to_90 = R_vs_azimuth["color_chart"][:, R_vs_azimuth["w"] <= 90]

    azimuth_map_90_to_180 = np.zeros_like(azimuth_map)
    azimuth_map_90_to_180[azimuth_map > 90] = azimuth_map[azimuth_map > 90]
    azimuth_array_90_to_180 = R_vs_azimuth["w"][R_vs_azimuth["w"] > 90]
    color_chart_90_to_180 = R_vs_azimuth["color_chart"][:, R_vs_azimuth["w"] > 90]

    im_R_0_to_90 = extract_h_map(
        img,
        azimuth_map_0_to_90,
        RGBPicture(color_chart_0_to_90),
        D1FloatArray(R_vs_azimuth["h"] + full_wave_plate),
        D1FloatArray(azimuth_array_0_to_90),
    )

    # plt.imshow(azimuth_map < 90)
    # plt.colorbar()
    # plt.show()

    im_R_90_to_180 = extract_h_map(
        img,
        azimuth_map_90_to_180,
        RGBPicture(color_chart_90_to_180),
        D1FloatArray(R_vs_azimuth["h"] + full_wave_plate),
        D1FloatArray(azimuth_array_90_to_180),
    )

    im_R = np.zeros_like(im_R_0_to_90)
    im_R[azimuth_map <= 90] = im_R_0_to_90[azimuth_map <= 90]
    im_R[azimuth_map > 90] = im_R_90_to_180[azimuth_map > 90]

    return im_R


def make_R_vs_azimuth_color_chart(
    alpha: float,
    max_R_without_full_wave: float = 500,
    full_wave_plate: float = 530,
    progress_callback: Callable[[float | None], None] = lambda p: None,
) -> ColorChartInfo:
    R_array = D1FloatArray(np.linspace(0, max_R_without_full_wave, 40))
    azimuth = D1FloatArray(np.linspace(0, 180, 40))

    R_vs_azimuth_color_chart = calc_color_chart(
        azimuth,
        R_array,
        lambda w, h: get_spectral_distribution(
            get_full_wave_plus_mineral_retardation_system(
                R=h, azimuth=np.radians(w), R0=full_wave_plate, alpha=alpha
            )
        )["rgb"],
        progress_callback=progress_callback,
    )
    # plt.imshow(R_vs_azimuth_color_chart["color_chart"])
    # plt.show()
    return R_vs_azimuth_color_chart


if __name__ == "__main__":
    import pandas as pd
    import matplotlib.pyplot as plt

    # r: ComputationResult = pd.read_pickle("../test/data/output/yamagami_class_inc.pkl")
    r: ComputationResult = pd.read_pickle(
        "../ebsd_adjustment/data_app/output_2025-05-21-17-49-00.niconavi"
    )

    alpha = r.color_chart.pol_lambda_alpha
    R_vs_azimuth_color_chart = make_R_vs_azimuth_color_chart(alpha)
