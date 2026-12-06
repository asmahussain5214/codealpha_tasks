
from src.predict import validate_input, SUPPORTED_DATASETS


def expect_error(test_name, function, error_type):
    try:
        function()
        print(f"FAIL: {test_name} - Expected {error_type.__name__}")
        return False

    except error_type:
        print(f"PASS: {test_name}")
        return True

    except Exception as error:
        print(f"FAIL: {test_name} - Unexpected {type(error).__name__}: {error}")
        return False


def main():
    print("\nINPUT VALIDATION TESTS")
    print("=" * 55)

    passed = 0
    failed = 0

    for dataset_name, features in SUPPORTED_DATASETS.items():
        print(f"\nDataset: {dataset_name.upper()}")

        valid_input = {feature: 0.0 for feature in features}

        # 1. Valid input
        try:
            result = validate_input(dataset_name, valid_input)
            assert list(result.columns) == features
            print("PASS: Valid numeric input")
            passed += 1
        except Exception as error:
            print(f"FAIL: Valid numeric input - {error}")
            failed += 1

        # 2. Missing feature
        test_input = valid_input.copy()
        test_input.pop(features[0])

        if expect_error(
            "Missing feature",
            lambda: validate_input(dataset_name, test_input),
            ValueError
        ):
            passed += 1
        else:
            failed += 1

        # 3. Unexpected feature
        test_input = valid_input.copy()
        test_input["unexpected_feature"] = 1

        if expect_error(
            "Unexpected feature",
            lambda: validate_input(dataset_name, test_input),
            ValueError
        ):
            passed += 1
        else:
            failed += 1

        # 4. Non-numeric input
        test_input = valid_input.copy()
        test_input[features[0]] = "invalid"

        if expect_error(
            "Non-numeric input",
            lambda: validate_input(dataset_name, test_input),
            ValueError
        ):
            passed += 1
        else:
            failed += 1

        # 5. Infinite input
        test_input = valid_input.copy()
        test_input[features[0]] = float("inf")

        if expect_error(
            "Infinite input",
            lambda: validate_input(dataset_name, test_input),
            ValueError
        ):
            passed += 1
        else:
            failed += 1

        # 6. Non-dictionary input
        if expect_error(
            "Non-dictionary input",
            lambda: validate_input(dataset_name, []),
            TypeError
        ):
            passed += 1
        else:
            failed += 1

    # 7. Unsupported dataset
    if expect_error(
        "Unsupported dataset",
        lambda: validate_input("unknown", {}),
        ValueError
    ):
        passed += 1
    else:
        failed += 1

    print("\n" + "=" * 55)
    print(f"PASSED: {passed}")
    print(f"FAILED: {failed}")
    print("=" * 55)


if __name__ == "__main__":
    main()
