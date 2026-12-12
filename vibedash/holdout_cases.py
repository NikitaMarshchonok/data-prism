"""A blind exam: public datasets with textbook answers, written down before the product saw them.

``real_data_cases`` is the development set: its failures were studied and fixed, so its score can no
longer show how the product does on data it has not seen.  This module is the held-out set.  Rules:

* The questions and the expected answers were written on 2026-12-12, before any of these files went
  through the product, from the datasets' documentation and the textbook analyses of them.
* The answer is scored, not only the routing: ``verdict`` is what a careful analyst concludes (a
  reliable difference or link, none, a fall, a seasonal cycle, a model better than guessing) and
  ``sign`` the direction of a link.  A confident answer with the wrong verdict is ``wrong``.
* The first run is recorded as it came out (``docs/BLIND_EXAM.md``).  Fixes are made for causes that
  also show on the development set or on synthetic data, never for one exam question; the exam is
  then run again and both scores are reported.  When the exam has been used to fix things it is
  retired and a new one is written.

The files are R's teaching datasets as published by the Rdatasets project (first column ``rownames``,
as people export them from R; time series as a decimal ``time`` column such as 1920.083).
"""

from __future__ import annotations

from typing import Dict, Tuple

from .real_data_cases import Case, Dataset

_R = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"

WRITTEN = "2026-12-12"

DATASETS: Dict[str, Dataset] = {
    "airquality": Dataset(f"{_R}/datasets/airquality.csv", "65d2c4afd976c169af9bb0bd97e9e78e1e8a185f1b52e2e3153e30f90c7fb5f8"),
    "cars": Dataset(f"{_R}/datasets/cars.csv", "08e75516e5fd1377db316a3ed790545c942dcf905c69f49d0c6f16873a4a6242"),
    "cars93": Dataset(f"{_R}/MASS/Cars93.csv", "76e8954021cf7587dfaee9b1903424a820e07d84bfed94b18eb163b4cc64fa76"),
    "chickwts": Dataset(f"{_R}/datasets/chickwts.csv", "f723987867327408ac455c37041ad4fb0bab2c7f3f0f18ef2e9e6f49992b8016"),
    "default": Dataset(f"{_R}/ISLR/Default.csv", "032b79d6f3de539777af8d211c8113c0087fb0e2cf2984bb9deba27573e3203d"),
    "faithful": Dataset(f"{_R}/datasets/faithful.csv", "5043db1e2c51c8e8fd67e0868c768ae589770cc76ad0ac0c5b7afd1fca31fc57"),
    "insectsprays": Dataset(f"{_R}/datasets/InsectSprays.csv", "d2957ac85b1cb22230d244e0cd06f41280cd7e918a0032c8c0d7578b9f53bfe8"),
    "iris": Dataset(f"{_R}/datasets/iris.csv", "398fadb8f48750d386d670e0b15c65944919682373bcaba59650c33eb5474362"),
    "lakehuron": Dataset(f"{_R}/datasets/LakeHuron.csv", "7fe634970d5b28128ade898c3932dbc4015fecbeb6dabc443efaf88a2fd037d8"),
    "mammals": Dataset(f"{_R}/MASS/mammals.csv", "2bef2807eaff76c617fcb7facb5873a2c840b120644493b68623a8f45a87c8a9"),
    "mtcars": Dataset(f"{_R}/datasets/mtcars.csv", "4d6dfa9b029dbcc15333a6e3598803fae8ae7c4d08605040b1706e6367695058"),
    "nile": Dataset(f"{_R}/datasets/Nile.csv", "d0452bea38c61e796a4eeb950bf91d20fb5c7f13d5822eadf5990fe54f9c8d07"),
    "nottem": Dataset(f"{_R}/datasets/nottem.csv", "634e2e374c5d59c1332e6e6de207d691cb4ebdcd007f7f0e2993ac2a19c90473"),
    "pima_tr": Dataset(f"{_R}/MASS/Pima.tr.csv", "78e6284c75bf81eaae97815f7d0dd2992a119629ec6622de7918258311c32a7a"),
    "plantgrowth": Dataset(f"{_R}/datasets/PlantGrowth.csv", "d1738e182d566ed045ce9a492671fc8f793ea33f42aaaa5b499b18e9438ee7fc"),
    "quakes": Dataset(f"{_R}/datasets/quakes.csv", "d674b6fb1a18dd004d44a987713f8d44b1ebe0a206f18a5f505e169c7f683926"),
    "salaries": Dataset(f"{_R}/carData/Salaries.csv", "72b916f5dc90dfe897975484944e5354197a79f97a5ee3f94f1ab6602367e975"),
    "seatbelts": Dataset(f"{_R}/datasets/Seatbelts.csv", "61f8faf2aba26fc848054e34e1abedbb292e01aa535cb2d3a9ecce8570b52567"),
    "sleep": Dataset(f"{_R}/datasets/sleep.csv", "5563ff4da6cf477df91551d9455f905dd0090cd82948fca985eda8a5440e548f"),
    "toothgrowth": Dataset(f"{_R}/datasets/ToothGrowth.csv", "b35e084a98731429169eb9b216c9b904e8b9ea127707b741bb8fc146354c26fe"),
    "txhousing": Dataset(f"{_R}/ggplot2/txhousing.csv", "dcd1d3d019f3a29dd4d3906334e05bc9080d9f2f52f10d302e9f6c258592a53d"),
    "usaccdeaths": Dataset(f"{_R}/datasets/USAccDeaths.csv", "7eb8927b29341a5abe4420a278e4e21100af1a14212d700a0f296f7462377b29"),
    "warpbreaks": Dataset(f"{_R}/datasets/warpbreaks.csv", "82c0482e94a5652b733f38c8fe6fbd18a062d761c4d71137fda63501a934a73f"),
    "women": Dataset(f"{_R}/datasets/women.csv", "ff95dfaa417b2da885d08a1e9844a73ccf398263ac29b823e227437e590b361c"),
}

LINK, NONE = "association", "no_reliable_difference"

# Each expected answer, with the reason a careful analyst gives it.
CASES: Tuple[Case, ...] = (
    # Group differences.
    Case("toothgrowth", "Does len differ between supp groups?", "associations", "len", also="supp", verdict=NONE),
    # OJ 20.7 vs VC 17.0, Welch t-test p = 0.06: not reliable on its own.
    Case("toothgrowth", "Does len depend on dose?", "associations", "len", also="dose", verdict=LINK, sign=1),
    # Means 10.6 / 19.7 / 26.1 for 0.5 / 1 / 2 mg; r = 0.80.
    Case("plantgrowth", "Does weight differ by group?", "associations", "weight", also="group", verdict=LINK),
    # One-way ANOVA p = 0.016 (trt2 above trt1).
    Case("chickwts", "Does weight differ by feed?", "associations", "weight", also="feed", verdict=LINK),
    # ANOVA p < 1e-9.
    Case("insectsprays", "Does count differ by spray?", "associations", "count", also="spray", verdict=LINK),
    # Sprays C, D, E kill far more; Kruskal-Wallis p < 1e-9.
    Case("sleep", "Does extra differ by group?", "associations", "extra", also="group", verdict=LINK),
    # The same 10 people took both drugs (column ID): paired t-test p = 0.003 (unpaired p = 0.08).
    Case("warpbreaks", "Does breaks differ by tension?", "associations", "breaks", also="tension", verdict=LINK),
    # Low tension breaks more; ANOVA p = 0.001.
    Case("salaries", "Does salary differ by sex?", "associations", "salary", also="sex", verdict=LINK),
    # Men 115k, women 101k; Welch p = 0.003 (a raw gap, not adjusted for rank).
    Case("salaries", "Отличается ли salary по rank?", "associations", "salary", also="rank", verdict=LINK),
    # Professors earn far more than assistant professors.
    Case("cars93", "Does Price differ by Origin?", "associations", "Price", also="Origin", verdict=NONE),
    # USA 18.6 vs non-USA 20.5; t-test p = 0.34.
    Case("mtcars", "Does mpg differ between am groups?", "associations", "mpg", also="am", verdict=LINK),
    # Manual 24.4 vs automatic 17.1; p = 0.001.
    # Links between measures.
    Case("airquality", "What is Ozone related to?", "associations", "Ozone", verdict=LINK),
    # Temp r = 0.70, Wind r = -0.60.
    Case("cars", "Is dist related to speed?", "associations", "dist", also="speed", verdict=LINK, sign=1),
    Case("mammals", "Is brain related to body?", "associations", "brain", also="body", verdict=LINK, sign=1),
    # Heavy tails (elephants); on the log scale r = 0.96.
    Case("mtcars", "What is mpg related to?", "associations", "mpg", verdict=LINK),
    # wt r = -0.87, cyl -0.85, disp -0.85.
    Case("quakes", "Is stations related to mag?", "associations", "stations", also="mag", verdict=LINK, sign=1),
    Case("faithful", "Is waiting related to eruptions?", "associations", "waiting", also="eruptions", verdict=LINK,
         sign=1),
    Case("women", "Is weight related to height?", "associations", "weight", also="height", verdict=LINK, sign=1),
    Case("iris", "Is Sepal.Width related to Sepal.Length?", "associations", "Sepal.Width", also="Sepal.Length",
         verdict=NONE),
    # Over all three species r = -0.12, p = 0.15 (within each species it is positive: Simpson's paradox).
    Case("seatbelts", "Did DriversKilled drop after the law?", "associations", "DriversKilled", also="law",
         verdict=LINK, sign=-1),
    # The 1983 seat-belt law: about 100 fewer drivers killed a month after it.
    # Over time.
    Case("nile", "How does value change over time?", "trends", "value", verdict="decrease"),
    # The Aswan dam works of 1898: the flow drops to a lower level.
    Case("lakehuron", "Is value declining over time?", "trends", "value", verdict="decrease"),
    # The lake level fell by about 2 feet over 1875-1972.
    Case("nottem", "Does value follow a seasonal cycle?", "trends", "value", verdict="detected", anywhere=True),
    # Monthly temperature at Nottingham: a strong yearly cycle.
    Case("usaccdeaths", "Is there a seasonal pattern in value?", "trends", "value", verdict="detected", anywhere=True),
    # Accidental deaths peak every July.
    # Prediction and forecasts.
    Case("pima_tr", "Predict type for new patients", "predict", "type", verdict="better"),
    Case("default", "Кто не вернёт кредит? Предскажи default", "predict", "default", verdict="better"),
    Case("iris", "Predict Species", "predict", "Species", verdict="better"),
    Case("usaccdeaths", "Forecast value for the next 12 months", "forecast_series", "value"),
    Case("txhousing", "Forecast sales for each city for the next 12 months", "forecast_panel", "sales"),
)
