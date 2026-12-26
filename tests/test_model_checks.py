import pytest

from model_checks import check_class_count


class Model:
    def __init__(self, output_shape):
        self.output_shape = output_shape


def test_fewer_classes_than_model_outputs_fails_clearly():
    # classes ["a"] with a 2-output model used to pass load_model, then describe()
    # raised IndexError on classes[1]
    with pytest.raises(SystemExit, match="model has 2 outputs but the .classes.json lists 1 classes"):
        check_class_count(Model((None, 2)), ["a"])


def test_more_classes_than_model_outputs_fails_clearly():
    with pytest.raises(SystemExit, match="model has 2 outputs but the .classes.json lists 3 classes"):
        check_class_count(Model((None, 2)), ["a", "b", "c"])


def test_equal_class_count_is_accepted():
    check_class_count(Model((None, 2)), ["a", "b"])  # no exception


def test_model_without_one_output_size_is_not_checked():
    check_class_count(object(), ["a"])  # no output_shape attribute
    check_class_count(Model([(None, 2), (None, 3)]), ["a"])  # several outputs: a list, skipped
