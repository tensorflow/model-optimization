# Placeholder: load py_library
# Placeholder: load py_test

package(
    default_applicable_licenses = ["//tensorflow_model_optimization:license"],
)

licenses(["notice"])

py_library(
    name = "algorithm",
    srcs = ["algorithm.py"],
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        # tensorflow dep1,
        "//tensorflow_model_optimization/python/core/common/keras/compression/internal:optimize",
        "//tensorflow_model_optimization/python/core/keras:compat",
    ],
)

py_library(
    name = "schedules",
    srcs = ["schedules.py"],
    # type_checking = True,
    deps = [
        # tensorflow dep1,
    ],
)

py_test(
    name = "schedules_test",
    srcs = [
        "schedules_test.py",
    ],
    # type_checking = True,
    deps = [
        ":schedules",
        # google/protobuf:use_fast_cpp_protos dep1,  # Automatically added
        # tensorflow dep1,
    ],
)
