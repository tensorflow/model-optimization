# Placeholder: load py_library

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "tensor_encoding",
    srcs = ["__init__.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/core",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/encoders",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/stages",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/testing",
        "//tensorflow_model_optimization/python/core/internal/tensor_encoding/utils",
    ],
)
