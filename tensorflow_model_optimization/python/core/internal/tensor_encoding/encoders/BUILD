# Placeholder: load py_library
# Placeholder: load py_test

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
    default_visibility = [
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding:__subpackages__",
    ],
)

licenses(["notice"])

py_library(
    name = "encoders",
    srcs = ["__init__.py"],
    # strict_deps = True,
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":common_encoders",
    ],
)

py_library(
    name = "common_encoders",
    srcs = ["common_encoders.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:core_encoder",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:gather_encoder",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:simple_encoder",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/stages:stages_impl",
    ],
)

py_test(
    name = "common_encoders_test",
    size = "small",
    srcs = ["common_encoders_test.py"],
    # type_checking = False,
    deps = [
        ":common_encoders",
        # absl/testing:parameterized dep1,
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:core_encoder",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:gather_encoder",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core:simple_encoder",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils:py_utils",
    ],
)
