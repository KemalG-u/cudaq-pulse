# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels whose kept loop rebinds a name of a bit (the truth of a condition
# on a classical answer) that another holder keeps too: the loops each
# keeps at unroll_threshold=0 and none written out, and, without passes,
# no unrealized cast where a name leaves the loop on the bit it entered on.
# Replaces the text checks of, from tests/kernel/test_loop_entry_bits.py:
#   test_a_kept_loop_drives_what_python_drives_for_every_combination_of_answers
#   test_a_name_that_leaves_the_loop_on_the_bit_it_entered_on_is_not_carried

import os
import re

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

_DEVICE = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)


@pulse.classical(max_latency_ns=0)
def _five() -> int:
    return 5


@pulse.classical(max_latency_ns=0)
def _flag() -> bool:
    return True


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _label(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


_HEAD = "def k(q):\n    d = get_drive_line(q)\n"
_ANSWER = "five.submit().result()"
# The bit, bound to x: the truth of a condition on a new answer.
_BIT = f"nx = not ({_ANSWER} == 5)\nx = not nx"
_FLAG = "nx = not flag.submit().result()\nx = not nx"
# The truth of a bool answer, bound to x, with the answer kept in f and no
# other reference to x's value left.
_OF_ANSWER = "f = flag.submit().result()\na = not f\nx = not a\na = 0"
_READOUT = "r = get_readout_line(q)\nm = readout(r, square(200, 0.05))\nsync(d, r)"


def _at(text: str, depth: int = 1) -> str:
    return "".join("    " * depth + line + "\n" for line in text.splitlines())


def _if(test: str, amplitude: float) -> str:
    return f"if {test}:\n    drive(d, square(40, {amplitude}))"


# The loop of three rounds that binds x to a new bit and then tests *test*.
def _rounds(test: str, bit: str = _BIT) -> str:
    return _at("for i in range(3):") + _at(bit + "\n" + _if(test, 0.12), 2)


# name -> (the kernel's body, its loops at unroll_threshold=0).
_CASES: dict[str, tuple[str, int]] = {
    "a second name": (_at(_BIT + "\ny = x") + _rounds("y"), 1),
    "a second name, tested before the rebinding": (
        _at(_BIT + "\ny = x") + _at("for i in range(3):") + _at(_if("y", 0.12) + "\n" + _BIT, 2),
        1,
    ),
    "a second name, both tested": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_if("x", 0.13) + "\n" + _BIT + "\n" + _if("y", 0.12), 2)
        + _at(_if("x", 0.14)),
        1,
    ),
    "not of it": (_at(_BIT + "\ny = not x") + _rounds("not y"), 1),
    "and of it": (_at(_BIT + "\ny = x and x") + _rounds("y"), 1),
    "or of it": (_at(_BIT + "\ny = x or x") + _rounds("y"), 1),
    "a list": (_at(_BIT + "\ny = [x]") + _rounds("y[0]"), 1),
    "a list of two": (_at(_BIT + "\na = [x, x]") + _rounds("a[1]") + _at(_if("a[0]", 0.13)), 1),
    "a tuple": (_at(_BIT + "\ny = (x, 1)") + _rounds("y[0]"), 1),
    "a dict": (_at(_BIT + "\na = {'k': x}") + _rounds("a['k']"), 1),
    "three names": (_at(_BIT + "\ny = x\nw = x") + _rounds("y") + _at(_if("w", 0.13)), 1),
    "an answer that is a bit": (_at(_FLAG + "\ny = x") + _rounds("y", _FLAG), 1),
    "after a readout": (
        _at("r = get_readout_line(q)\nm = readout(r, square(200, 0.05))\nsync(d, r)")
        + _at(_BIT + "\ny = x")
        + _rounds("y"),
        1,
    ),
    "before a readout": (
        _at(_BIT + "\ny = x")
        + _at("r = get_readout_line(q)\nm = readout(r, square(200, 0.05))\nsync(d, r)")
        + _rounds("y"),
        1,
    ),
    "the second name rebound, the first tested": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(f"ny = not ({_ANSWER} == 5)\ny = not ny\n" + _if("x", 0.12), 2)
        + _at(_if("y", 0.13)),
        1,
    ),
    "both names rebound to one value": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_if("y", 0.12) + "\n" + _BIT + "\ny = x", 2)
        + _at(_if("y", 0.13)),
        1,
    ),
    # Refused before ("one loop value carried to two different values").
    "both names rebound to two values": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(
            _if("y", 0.12)
            + "\n"
            + _if("x", 0.15)
            + "\n"
            + _BIT
            + f"\nny = not ({_ANSWER} == 5)\ny = not ny",
            2,
        )
        + _at(_if("y", 0.13) + "\n" + _if("x", 0.14)),
        1,
    ),
    "two bits exchanged, a third name on one": (
        _at(_BIT + f"\nny = not ({_ANSWER} == 5)\ny = not ny\nz = x")
        + _at("for i in range(3):")
        + _at("x, y = y, x\n" + _if("z", 0.12) + "\n" + _if("x", 0.15), 2)
        + _at(_if("y", 0.13)),
        1,
    ),
    "tested in a loop inside": (
        _at(_BIT + "\ny = x")
        + _at("for j in range(2):")
        + _at(_BIT + "\nfor i in range(2):", 2)
        + _at(_if("y", 0.12), 3),
        2,
    ),
    "rebound in a loop inside": (
        _at(_BIT + "\ny = x")
        + _at("for j in range(2):")
        + _at(_if("y", 0.16) + "\nfor i in range(2):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        2,
    ),
    "held twice in the body of a loop around": (
        _at(_BIT)
        + _at("for j in range(2):")
        + _at("y = x\nfor i in range(2):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        1,
    ),
    "made in the body of a loop around": (
        _at("for j in range(2):")
        + _at(_BIT + "\ny = x\nfor i in range(2):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        2,
    ),
    "two loops, the second name bound again between": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(2):")
        + _at(_BIT + "\n" + _if("y", 0.12), 2)
        + _at("y = x\nfor i in range(2):")
        + _at(_BIT + "\n" + _if("y", 0.13), 2),
        2,
    ),
    "inside an arm of an if on it": (
        _at(_BIT + "\ny = x\nif y:")
        + _at("for i in range(3):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        1,
    ),
    "inside an arm of an if on another bit": (
        _at(_BIT + f"\ny = x\nnz = not ({_ANSWER} == 5)\nz = not nz\nif z:")
        + _at("for i in range(3):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        1,
    ),
    # The other holder has the bit's id and no reference to x's value.
    "the answer itself": (_at(_OF_ANSWER) + _rounds("f", _FLAG), 1),
    "a second bit made from the answer": (
        _at(_OF_ANSWER + "\na = not f\ny = not a\na = 0") + _rounds("y", _FLAG),
        1,
    ),
    "the negation of the answer": (_at(_OF_ANSWER + "\nnf = not f") + _rounds("nf", _FLAG), 1),
    "the answer itself, after a readout": (
        _at(_READOUT + "\n" + _OF_ANSWER) + _rounds("f", _FLAG),
        1,
    ),
    # Each bit is kept, not only the first: the answer's bit is the second.
    "the answer itself, after another bit": (
        _at("nw = not flag.submit().result()\nw = not nw\n" + _OF_ANSWER)
        + _rounds("f", _FLAG)
        + _at(_if("w", 0.13)),
        1,
    ),
    "the answer itself, tested before the rebinding": (
        _at(_OF_ANSWER) + _at("for i in range(3):") + _at(_if("f", 0.12) + "\n" + _FLAG, 2),
        1,
    ),
    # Guards.
    # Compiled before, and written out: inside the arm of `if x:` the first
    # round's `if x:` is the jump Python takes, once the trace has found
    # that two names of the bit enter the loop.
    "a loop in an arm, left by a test the arm settles": (
        _at(_BIT + "\ny = x\nif x:")
        + _at("for i in range(3):", 2)
        + _at(
            "if y:\n    y = x\n    drive(d, square(40, 0.11))\n"
            "if x:\n    break\n"
            f"if y:\n    t = not ({_ANSWER} == 5)\n    x = not t\n"
            "x, y = y, x",
            3,
        ),
        0,
    ),
    "a test the round settles, then a value an if cannot choose": (
        _at(_BIT + "\ny = x\nif y:")
        + _at("for i in range(3):", 2)
        + _at(
            "if y:\n    break\n"
            "x = y\n"
            "if x:\n    drive(d, square(40, 0.11))\n"
            f"t = not (x if y else {_ANSWER} == 5)\n"
            "y = not t",
            3,
        )
        + _at(_if("y", 0.13)),
        0,
    ),
    "one holder": (_at(_BIT) + _at("for i in range(3):") + _at(_if("x", 0.12) + "\n" + _BIT, 2), 1),
    "an unused second holder": (
        _at(_BIT + "\ny = x") + _at("for i in range(3):") + _at(_if("x", 0.12) + "\n" + _BIT, 2),
        1,
    ),
    "the list's slot is rebound": (
        _at(_BIT + "\na = [x]\ny = x")
        + _at("for i in range(3):")
        + _at(_BIT + "\na[0] = x\n" + _if("y", 0.12), 2)
        + _at(_if("a[0]", 0.13)),
        0,
    ),
    "rebound to a number": (
        _at(_BIT + "\ny = x") + _at("for i in range(3):") + _at("x = 1\n" + _if("y", 0.12), 2),
        1,
    ),
    # A loop of no rounds is no loop, also where every loop is kept.
    "a loop of no rounds": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(0):")
        + _at(_BIT + "\n" + _if("y", 0.12), 2)
        + _at(_if("y", 0.13)),
        0,
    ),
    # Written out, as before: the test of the number is one of the bit, and
    # the names entering the loop are checked from it on.
    "a number it chose": (_at(_BIT + "\ny = 1 if x else 0") + _rounds("y == 1"), 0),
    "a test settled before the loop": (
        _at(_BIT + "\ny = x\nif x:\n    if x:\n        drive(d, square(40, 0.11))") + _rounds("y"),
        0,
    ),
}
_HELPERS = {
    "a helper tests it": (
        "def test(d, y, a):\n    if y:\n        drive(d, square(40, a))\n",
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_BIT + "\ntest(d, y, 0.12)\ntest(d, x, 0.13)", 2),
        1,
    ),
    "a helper makes it": (
        f"def bit():\n    nx = not ({_ANSWER} == 5)\n    return not nx\n",
        _at("x = bit()\ny = x")
        + _at("for i in range(3):")
        + _at("x = bit()\n" + _if("y", 0.12), 2),
        1,
    ),
    "a helper makes the round's bit, the answer is the other holder": (
        "def bit():\n    n = not flag.submit().result()\n    return not n\n",
        _at(_OF_ANSWER) + _at("for i in range(3):") + _at("x = bit()\n" + _if("f", 0.12), 2),
        1,
    ),
    "a helper's loop, given it twice": (
        "def rounds(d, x, y):\n" + _rounds("y"),
        _at(_BIT + "\nrounds(d, x, x)"),
        1,
    ),
}
_SOURCES = {name: (_HEAD + body, loops) for name, (body, loops) in _CASES.items()}
_SOURCES.update(
    (name, (helper + _HEAD + body, loops)) for name, (helper, body, loops) in _HELPERS.items()
)


def _compiled(source, **options):
    scope = {"five": _five, "flag": _flag}
    exec(compile(source, "<loop entry bits>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(_DEVICE.qudits[0])


# A body that binds a name to the bit it holds already, or exchanges two
# names of one bit: (the kernel, the statement that does it, what the same
# kernel has in its place).
_SAME_BIT = {
    "bound again to the bit": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_if(f"{_ANSWER} == 5", 0.11) + "\n" + _if("y", 0.12) + "\ny = x", 2),
        "        y = x\n",
        "",
    ),
    "two names of it exchanged": (
        _at(_BIT + "\nw = x")
        + _at("for i in range(3):")
        + _at(_if("w", 0.11) + "\nw, x = x, w", 2)
        + _at(_if("x", 0.12)),
        "        w, x = x, w\n",
        "",
    ),
    "two names of it exchanged, and nothing else": (
        _at(_BIT + "\nw = x")
        + _at("for i in range(3):")
        + _at("w, x = x, w", 2)
        + _at(_if("w", 0.12)),
        "        w, x = x, w\n",
        "        pass\n",
    ),
    "bound to the bit in an arm": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at("if y:\n    x = y\n" + _if("y", 0.12), 2)
        + _at(_if("x", 0.13)),
        "        if y:\n            x = y\n",
        "        if y:\n            pass\n",
    ),
    "bound to the bit made again from its answer": (
        _at(_OF_ANSWER)
        + _at("for i in range(3):")
        + _at(_if("x", 0.12) + "\na = not f\nx = not a", 2),
        "        a = not f\n        x = not a\n",
        "",
    ),
}


# The loops each kernel keeps where every loop is kept, and none written out.
for name, (source, _) in _SOURCES.items():
    case(f"kept_{_label(name)}", _compiled(source, unroll_threshold=0).mlir())
    case(f"written_out_{_label(name)}", _compiled(source, unroll_threshold=10**6).mlir())
# CHECK-LABEL: // CASE: kept_a_second_name{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_second_name{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_second_name_tested_before_the_rebinding{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_second_name_tested_before_the_rebinding{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_second_name_both_tested{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_second_name_both_tested{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_not_of_it{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_not_of_it{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_and_of_it{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_and_of_it{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_or_of_it{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_or_of_it{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_list{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_list{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_list_of_two{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_list_of_two{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_tuple{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_tuple{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_dict{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_dict{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_three_names{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_three_names{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_an_answer_that_is_a_bit{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_an_answer_that_is_a_bit{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_after_a_readout{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_after_a_readout{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_before_a_readout{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_before_a_readout{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_second_name_rebound_the_first_tested{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_second_name_rebound_the_first_tested{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_both_names_rebound_to_one_value{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_both_names_rebound_to_one_value{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_both_names_rebound_to_two_values{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_both_names_rebound_to_two_values{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_two_bits_exchanged_a_third_name_on_one{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_two_bits_exchanged_a_third_name_on_one{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_tested_in_a_loop_inside{{$}}
# CHECK-COUNT-2: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_tested_in_a_loop_inside{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_rebound_in_a_loop_inside{{$}}
# CHECK-COUNT-2: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_rebound_in_a_loop_inside{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_held_twice_in_the_body_of_a_loop_around{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_held_twice_in_the_body_of_a_loop_around{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_made_in_the_body_of_a_loop_around{{$}}
# CHECK-COUNT-2: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_made_in_the_body_of_a_loop_around{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_two_loops_the_second_name_bound_again_between{{$}}
# CHECK-COUNT-2: scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_two_loops_the_second_name_bound_again_between{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_inside_an_arm_of_an_if_on_it{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_inside_an_arm_of_an_if_on_it{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_inside_an_arm_of_an_if_on_another_bit{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_inside_an_arm_of_an_if_on_another_bit{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_answer_itself{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_answer_itself{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_second_bit_made_from_the_answer{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_second_bit_made_from_the_answer{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_negation_of_the_answer{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_negation_of_the_answer{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_answer_itself_after_a_readout{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_answer_itself_after_a_readout{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_answer_itself_after_another_bit{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_answer_itself_after_another_bit{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_answer_itself_tested_before_the_rebinding{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_answer_itself_tested_before_the_rebinding{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_loop_in_an_arm_left_by_a_test_the_arm_settles{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_loop_in_an_arm_left_by_a_test_the_arm_settles{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_test_the_round_settles_then_a_value_an_if_cannot_choose{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_test_the_round_settles_then_a_value_an_if_cannot_choose{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_one_holder{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_one_holder{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_an_unused_second_holder{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_an_unused_second_holder{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_the_list_s_slot_is_rebound{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_the_list_s_slot_is_rebound{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_rebound_to_a_number{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_rebound_to_a_number{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_loop_of_no_rounds{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_loop_of_no_rounds{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_number_it_chose{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_number_it_chose{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_test_settled_before_the_loop{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_test_settled_before_the_loop{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_helper_tests_it{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_helper_tests_it{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_helper_makes_it{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_helper_makes_it{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_helper_makes_the_round_s_bit_the_answer_is_the_other_holder{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_helper_makes_the_round_s_bit_the_answer_is_the_other_holder{{$}}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: kept_a_helper_s_loop_given_it_twice{{$}}
# CHECK:       scf.for{{ }}
# CHECK-NOT:   scf.for{{ }}
# CHECK-LABEL: // CASE: written_out_a_helper_s_loop_given_it_twice{{$}}
# CHECK-NOT:   scf.for{{ }}

# Without passes, a name that leaves the loop on the bit it entered on.
for name, (body, _, _) in _SAME_BIT.items():
    source = _HEAD + body
    case(f"same_bit_{_label(name)}", _compiled(source, passes=(), unroll_threshold=0).mlir())
# CHECK-LABEL: // CASE: same_bit_bound_again_to_the_bit{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: same_bit_two_names_of_it_exchanged{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: same_bit_two_names_of_it_exchanged_and_nothing_else{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: same_bit_bound_to_the_bit_in_an_arm{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: same_bit_bound_to_the_bit_made_again_from_its_answer{{$}}
# CHECK-NOT:   unrealized_conversion_cast
