"""Column-level transformers. Importing this package registers all of them."""

from .aggregates import GroupAggregates
from .auto import AutoPreprocessor
from .cleaning import (
    CastTypes,
    CleanFeatureNames,
    DropColumns,
    DropConstant,
    DropHighCardinality,
    DropIdentifiers,
    DropLeakage,
    DropSparseColumns,
    OutlierClip,
    RareCategories,
    StringClean,
)
from .dates import DateDiff, DateParts
from .encode import (
    BinaryEncode,
    BooleanEncode,
    CatBoostEncode,
    CountEncode,
    Encode,
    FrequencyEncode,
    HashingEncode,
    LeaveOneOutEncode,
    OneHotEncode,
    OrdinalEncode,
    QuantileTargetEncode,
    TargetEncode,
    WOEEncode,
)
from .imbalance import ImbalanceSampler
from .impute import Impute
from .numeric import Arithmetic, Discretize, FunctionTransform, Polynomial, PowerTransform, Splines, register_function
from .reduce import Reduce
from .router import ColumnRouter
from .scale import Scale
from .selection import (
    DropCorrelated,
    ModelBased,
    PermutationSelect,
    RFESelect,
    SequentialSelect,
    StabilitySelect,
    Univariate,
    VarianceThresholdSelect,
)
from .target import TargetTransformed

__all__ = [
    "AutoPreprocessor", "Arithmetic", "BinaryEncode", "BooleanEncode", "CastTypes", "CatBoostEncode",
    "CleanFeatureNames", "ColumnRouter", "CountEncode", "DateDiff", "DateParts", "Discretize", "DropColumns",
    "DropConstant", "DropCorrelated", "DropHighCardinality", "DropIdentifiers", "DropLeakage", "DropSparseColumns",
    "Encode", "FrequencyEncode", "FunctionTransform", "GroupAggregates", "HashingEncode", "ImbalanceSampler",
    "Impute", "LeaveOneOutEncode", "ModelBased", "OneHotEncode", "OrdinalEncode", "OutlierClip",
    "PermutationSelect", "Polynomial", "PowerTransform", "QuantileTargetEncode", "RareCategories", "Reduce",
    "RFESelect", "Scale", "SequentialSelect", "Splines", "StabilitySelect", "StringClean", "TargetEncode",
    "TargetTransformed", "Univariate", "VarianceThresholdSelect", "WOEEncode", "register_function",
]
