"""Raw output of importer.py, for whoever picks and names facts. This is not a page to read.

Claims from Mathlib's theorems, with no edit by hand. A program made
the names. Some say less than the claim: a condition may be missing from the name. Read the
claim, not the name, and give a fact a name by hand before it goes into ``lanky.known``.
"""

from __future__ import annotations

from lanky import Complex, Fin, Nat, Real, claim, exp, has_sum, log, real, sqrt


@claim
def when_x_squared_is_at_most_y(
    x: Real, y: Real, y_nonnegative: y >= 0
) -> (x**2 <= y) == ((-sqrt(y) <= x) & (x <= sqrt(y))):
    ...


@claim
def abs_of_exp_is_exp(x: Real) -> abs(exp(x)) == exp(x):
    ...


@claim
def exp_of_a_sum_is_exp_times_exp(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):
    ...


@claim
def exp_of_log_is_x(x: Real, x_positive: x > 0) -> exp(log(x)) == x:
    ...


@claim
def exp_of_minus_x_is_one_over_exp(x: Real) -> exp(-x) == 1 / exp(x):
    ...


@claim
def exp_is_positive(x: Real) -> exp(x) > 0:
    ...


@claim
def exp_of_a_difference_is_exp_over_exp(
    x: Real, y: Real
) -> exp(x - y) == exp(x) / exp(y):
    ...


@claim
def when_x_is_at_most_square_root(
    x: Real, y: Real, x_nonnegative: x >= 0, y_nonnegative: y >= 0
) -> (x <= sqrt(y)) == (x**2 <= y):
    ...


@claim
def log_of_exp_is_x(x: Real) -> log(exp(x)) == x:
    ...


@claim
def log_is_negative(x: Real, x_positive: x > 0, x_not_too_large: x < 1) -> log(x) < 0:
    ...


@claim
def log_of_1_is_zero() -> log(1) == 0:
    ...


@claim
def log_is_positive(x: Real, x_not_too_small: x > 1) -> log(x) > 0:
    ...


@claim
def square_root_squared_is_x(x: Real, x_nonnegative: x >= 0) -> sqrt(x)**2 == x:
    ...


@claim
def when_square_root_is_below_y(
    x: Real, y: Real, x_nonnegative: x >= 0, y_nonnegative: y >= 0
) -> (sqrt(x) < y) == (x < y**2):
    ...


@claim
def square_root_of_a_square_is_x(x: Real, x_nonnegative: x >= 0) -> sqrt(x**2) == x:
    ...


@claim
def exp_of_half_x(x: Real) -> exp(x / 2) == sqrt(exp(x)):
    ...


@claim
def exp_of_0_is_1() -> exp(0) == 1:
    ...


@claim
def equal_values_of_square_root(
    x: Real, y: Real, x_nonnegative: x >= 0, y_nonnegative: y >= 0
) -> (sqrt(x) == sqrt(y)) == (x == y):
    ...


@claim
def square_root_of_1_is_1() -> sqrt(1) == 1:
    ...


@claim
def square_root_of_0_is_zero() -> sqrt(0) == 0:
    ...


@claim
def upper_bound_on_exp_of_abs(x: Real) -> exp(abs(x)) <= exp(x) + exp(-x):
    ...


@claim
def equal_values_of_exp(x: Real, y: Real) -> (exp(x) == exp(y)) == (x == y):
    ...


@claim
def comparing_values_of_exp(x: Real, y: Real) -> (exp(x) <= exp(y)) == (x <= y):
    ...


@claim
def comparing_values_of_exp_2(x: Real, y: Real) -> (exp(x) < exp(y)) == (x < y):
    ...


@claim
def exp_is_not_negative(x: Real) -> exp(x) >= 0:
    ...


@claim
def log_grows(
    x: Real, y: Real, x_positive: x > 0, x_at_most_y: x <= y
) -> log(x) <= log(y):
    ...


@claim
def log_grows_if_x_positive(
    x: Real, y: Real, x_positive: x > 0, x_below_y: x < y
) -> log(x) < log(y):
    ...


@claim
def log_is_not_negative(x: Real, x_not_too_small: x >= 1) -> log(x) >= 0:
    ...


@claim
def exp_is_at_least_1(x: Real, x_nonnegative: x >= 0) -> exp(x) >= 1:
    ...


@claim
def abs_is_at_most_square_root(x: Real, y: Real, given: x**2 <= y) -> abs(x) <= sqrt(y):
    ...


@claim
def exp_is_not_zero(x: Real) -> exp(x) != 0:
    ...


@claim
def when_log_is_negative(x: Real, x_positive: x > 0) -> (log(x) < 0) == (x < 1):
    ...


@claim
def exp_grows(a: Real, b: Real, a_at_most_b: a <= b) -> exp(a) <= exp(b):
    ...


@claim
def when_square_root_is_zero(
    x: Real, x_nonnegative: x >= 0
) -> (sqrt(x) == 0) == (x == 0):
    ...


@claim
def square_root_grows_if_x_nonnegative(
    x: Real, y: Real, x_nonnegative: x >= 0, x_below_y: x < y
) -> sqrt(x) < sqrt(y):
    ...


@claim
def when_square_root_is_not_zero(
    x: Real, x_nonnegative: x >= 0
) -> (sqrt(x) != 0) == (x != 0):
    ...


@claim
def exp_is_one_to_one(a1: Real, a2: Real, same_exp: exp(a1) == exp(a2)) -> a1 == a2:
    ...


@claim
def log_is_one_to_one(
    x1: Real,
    x2: Real,
    x1_positive: x1 > 0,
    x2_positive: x2 > 0,
    same_log: log(x1) == log(x2),
) -> x1 == x2:
    ...


@claim
def square_root_times_square_root_is_x(
    x: Real, x_nonnegative: x >= 0
) -> sqrt(x) * sqrt(x) == x:
    ...


@claim
def square_root_of_a_product_is_x(x: Real, x_nonnegative: x >= 0) -> sqrt(x * x) == x:
    ...


@claim
def x_plus_1_is_at_most_exp(x: Real) -> x + 1 <= exp(x):
    ...


@claim
def x_plus_1_is_below_exp(x: Real, x_nonzero: x != 0) -> x + 1 < exp(x):
    ...


@claim
def when_exp_is_1(x: Real) -> (exp(x) == 1) == (x == 0):
    ...


@claim
def when_exp_is_at_most_1(x: Real) -> (exp(x) <= 1) == (x <= 0):
    ...


@claim
def when_exp_is_below_1(x: Real) -> (exp(x) < 1) == (x < 0):
    ...


@claim
def exp_of_1_is_above_2() -> exp(1) > 2:
    ...


@claim
def exp_grows_if_a_below_b(a: Real, b: Real, a_below_b: a < b) -> exp(a) < exp(b):
    ...


@claim
def upper_bound_on_x(x: Real, c: Real, c_positive: c > 0) -> x <= 1 / c * exp(c * x):
    ...


@claim
def comparing_values_of_log(
    x: Real, y: Real, x_positive: x > 0, y_positive: y > 0
) -> (log(x) <= log(y)) == (x <= y):
    ...


@claim
def comparing_values_of_log_if_x_positive(
    x: Real, y: Real, x_positive: x > 0, y_positive: y > 0
) -> (log(x) < log(y)) == (x < y):
    ...


@claim
def when_log_is_not_negative(x: Real, x_positive: x > 0) -> (log(x) >= 0) == (x >= 1):
    ...


@claim
def log_reaches_every_number(b: Real) -> any(b == log(a) for a in Real):
    ...


@claim
def x_times_log_is_not_negative(x: Real, x_not_too_small: x >= 1) -> x * log(x) >= 0:
    ...


@claim
def when_exp_is_at_least_1(x: Real) -> (exp(x) >= 1) == (x >= 0):
    ...


@claim
def when_exp_is_above_1(x: Real) -> (exp(x) > 1) == (x > 0):
    ...


@claim
def square_root_of_a_square_is_abs(x: Real) -> sqrt(x**2) == abs(x):
    ...


@claim
def twice_x_is_at_most_exp(x: Real) -> 2 * x <= exp(x):
    ...


@claim
def square_root_of_2_is_above_1() -> sqrt(2) > 1:
    ...


@claim
def upper_bound_on_square_root_of_1_plus_x(
    x: Real, x_not_too_small: x >= -1
) -> sqrt(1 + x) <= 1 + x / 2:
    ...


@claim
def square_root_is_positive(x: Real, x_positive: x > 0) -> sqrt(x) > 0:
    ...


@claim
def exp_grows_if_x_at_most_y(x: Real, y: Real, x_at_most_y: x <= y) -> exp(x) <= exp(y):
    ...


@claim
def exp_of_1_is_below_3() -> exp(1) < 3:
    ...


@claim
def x_is_at_most_square_root(x: Real, y: Real, given: x**2 <= y) -> x <= sqrt(y):
    ...


@claim
def x_is_below_square_root(x: Real, y: Real, given: x**2 < y) -> x < sqrt(y):
    ...


@claim
def log_grows_if_a_positive(
    a: Real, b: Real, a_positive: a > 0, b_positive: b > 0, a_below_b: a < b
) -> log(a) < log(b):
    ...


@claim
def when_x_is_at_most_log(
    x: Real, y: Real, y_positive: y > 0
) -> (x <= log(y)) == (exp(x) <= y):
    ...


@claim
def when_log_is_at_most_y(
    x: Real, y: Real, x_positive: x > 0
) -> (log(x) <= y) == (x <= exp(y)):
    ...


@claim
def when_log_is_below_y(
    x: Real, y: Real, x_positive: x > 0
) -> (log(x) < y) == (x < exp(y)):
    ...


@claim
def when_x_is_below_log(
    x: Real, y: Real, y_positive: y > 0
) -> (x < log(y)) == (exp(x) < y):
    ...


@claim
def when_square_root_is_y_if_x_nonnegative(
    x: Real, y: Real, x_nonnegative: x >= 0, y_nonnegative: y >= 0
) -> (sqrt(x) == y) == (x == y**2):
    ...


@claim
def square_root_grows_if_a_nonnegative(
    a: Real, b: Real, a_nonnegative: a >= 0, b_nonnegative: b >= 0, a_below_b: a < b
) -> sqrt(a) < sqrt(b):
    ...


@claim
def exp_approximated(x: Real, x_small: abs(x) <= 1) -> abs(exp(x) - 1) <= 2 * abs(x):
    ...


@claim
def lower_bound_on_exp(x: Real) -> exp(1) * x <= exp(x):
    ...


@claim
def series_for_log_of_1_plus_a(
    a: Real,
    a_nonnegative: a >= 0,
) -> (
    has_sum(sum(2 * (1 / (2 * k + 1)) * (a / (a + 2))**(2 * k + 1) for k in Nat), log(1 + a))
):
    ...


@claim
def lower_bound_on_exp_of_minus_x(x: Real) -> 1 - x <= exp(-x):
    ...


@claim
def lower_bound_on_exp_of_minus_x_if_x_nonzero(
    x: Real, x_nonzero: x != 0
) -> 1 - x < exp(-x):
    ...


@claim
def abs_of_a_product_is_below_1(
    x: Real, x_positive: x > 0, x_not_too_large: x <= 1
) -> abs(log(x) * x) < 1:
    ...


@claim
def upper_bound_on_exp_of_minus_1() -> exp(-1) < 1 / 2:
    ...


@claim
def one_over_square_root_of_2_minus_1() -> 1 / (sqrt(2) - 1) == sqrt(2) + 1:
    ...


@claim
def minus_square_root_is_at_most_x(x: Real, y: Real, given: x**2 <= y) -> -sqrt(y) <= x:
    ...


@claim
def minus_square_root_is_below_x(x: Real, y: Real, given: x**2 < y) -> -sqrt(y) < x:
    ...


@claim
def square_root_of_a_product_is_abs(x: Real) -> sqrt(x * x) == abs(x):
    ...


@claim
def log_is_at_most_x_minus_1(x: Real, x_positive: x > 0) -> log(x) <= x - 1:
    ...


@claim
def log_is_below_x_minus_1(
    x: Real, x_positive: x > 0, x_allowed: x != 1
) -> log(x) < x - 1:
    ...


@claim
def lower_bound_on_log_of_1_plus_x(
    x: Real, x_positive: x > 0
) -> 2 * x / (x + 2) < log(1 + x):
    ...


@claim
def series_for_log_of_1_plus_one_over_a(
    a: Real,
    a_positive: a > 0,
) -> (
    has_sum(sum(2 * (1 / (2 * k + 1)) * (1 / (2 * a + 1))**(2 * k + 1) for k in Nat), log(1 + 1 / a))
):
    ...


@claim
def when_square_root_is_y_if_y_nonnegative(
    x: Real, y: Real, x_nonnegative: x >= 0, y_nonnegative: y >= 0
) -> (sqrt(x) == y) == (x == y * y):
    ...


@claim
def lower_bound_on_log_of_1_plus_x_if_x_nonnegative(
    x: Real, x_nonnegative: x >= 0
) -> 2 * x / (x + 2) <= log(1 + x):
    ...


@claim
def upper_bound_on_square_root_of_2() -> sqrt(2) < 3 / 2:
    ...


@claim
def exp_approximated_if_x_small(
    x: Real, x_small: abs(x) <= 1
) -> abs(exp(x) - 1 - x) <= x**2:
    ...


@claim
def lower_bound_on_log(x: Real, x_positive: x > 0) -> 1 - 1 / x <= log(x):
    ...


@claim
def lower_bound_on_exp_of_minus_1(y: Real) -> y * exp(-y) <= exp(-1):
    ...


@claim
def upper_bound_on_abs_of_a_difference(
    x: Real, x_small: abs(x) <= 1
) -> abs(exp(x) - 1 - x) <= abs(x)**2:
    ...


@claim
def lower_bound_on_exp_if_x_nonnegative(
    x: Real, x_nonnegative: x >= 0
) -> 1 + x + x**2 / 2 <= exp(x):
    ...


@claim
def x_is_1(x: Real, x_positive: x > 0, given: log(x) == 0) -> x == 1:
    ...


@claim
def log_is_not_zero(x: Real, x_positive: x > 0, x_allowed: x != 1) -> log(x) != 0:
    ...


@claim
def series_for_log_of_1_plus_x_minus_log_of_1_minus_x(
    x: Real,
    x_small: abs(x) < 1,
) -> (
    has_sum(sum(2 * (1 / (2 * k + 1)) * x**(2 * k + 1) for k in Nat), log(1 + x) - log(1 - x))
):
    ...


@claim
def series_for_minus_log_of_1_minus_x(
    x: Real, x_small: abs(x) < 1
) -> has_sum(sum(x**(n + 1) / (n + 1) for n in Nat), -log(1 - x)):
    ...


@claim
def upper_bound_on_exp(
    x: Real, x_nonnegative: x >= 0, x_not_too_large: x < 1
) -> exp(x) <= 1 / (1 - x):
    ...


@claim
def exp_is_below_1_over_1_minus_x(
    x: Real, x_positive: x > 0, x_not_too_large: x < 1
) -> exp(x) < 1 / (1 - x):
    ...


@claim
def exp_of_a_product(x: Real, n: Nat) -> exp(n * x) == exp(x)**n:
    ...


@claim
def upper_bound_on_a_sum(
    x: Real,
    n: Nat,
    x_nonnegative: x >= 0,
    x_not_too_large: x < 1,
) -> (
    sum(x**(2 * i + 1) / (2 * i + 1) for i in Fin[n]) <= 1 / 2 * log((1 + x) / (1 - x))
):
    ...


@claim
def upper_bound_on_1_over_2_times_log_of_a_quotient(
    x: Real,
    n: Nat,
    x_nonnegative: x >= 0,
    x_not_too_large: x < 1,
) -> (
    1 / 2 * log((1 + x) / (1 - x)) <= sum(x**(2 * i + 1) / (2 * i + 1) for i in Fin[n]) + x**(2 * n + 1) / (1 - x**2)
):
    ...


@claim
def number_1_over_2_times_log_of_a_quotient_approximated(
    x: Real,
    n: Nat,
    x_small: abs(x) < 1,
) -> (
    abs(1 / 2 * log((1 + x) / (1 - x)) - sum(x**(2 * i + 1) / (2 * i + 1) for i in Fin[n])) <= abs(x)**(2 * n + 1) / (1 - x**2)
):
    ...


@claim
def upper_bound_on_abs_of_a_sum(
    x: Real,
    n: Nat,
    x_small: abs(x) < 1,
) -> (
    abs(sum(x**(i + 1) / (i + 1) for i in Fin[n]) + log(1 - x)) <= abs(x)**(n + 1) / (1 - abs(x))
):
    ...


@claim
def complex_abs_of_exp_is_exp_of_real(z: Complex) -> abs(exp(z)) == exp(real(z)):
    ...


@claim
def complex_upper_bound_on_abs_of_exp(x: Complex) -> abs(exp(x)) <= exp(abs(x)):
    ...
