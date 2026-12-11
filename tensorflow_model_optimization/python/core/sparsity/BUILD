# Placeholder: load py_library

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "sparsity",
    srcs = ["__init__.py"],
    # strict_deps = True,
    # type_checking = False,
    deps = [
        "//tensorflow_model_optimization/python/core/sparsity/keras",  # buildcleaner: keep
    ],
)
