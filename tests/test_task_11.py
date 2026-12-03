import pytest

from project.task11 import nodes_count, program_to_tree, tree_to_program


@pytest.mark.parametrize(
    "program",
    [
        """
        let g is graph
        add edge (1, "a", 2) to g
        let q = ("a" | b)^[1..3] . b & "c"
        let result = for v in [1, 2] return u, v
          where u reachable from v in g by q
        remove vertices [2] from g
        """,
        """
        let g is graph
        add vertex 1 to g
        remove vertex 1 from g
        """,
        """
        let q = "a" | b
        let p = q ^ [0..]
        let result = return u, v where u reachable from v in g by p
        """,
        "let g is graph <EOF>",
    ],
)
def test_program_roundtrip(program):
    tree, is_valid = program_to_tree(program)
    assert is_valid

    reconstructed_program = tree_to_program(tree)
    reconstructed_tree, reconstructed_is_valid = program_to_tree(reconstructed_program)
    assert reconstructed_is_valid

    assert nodes_count(tree) == nodes_count(reconstructed_tree)


@pytest.mark.parametrize(
    "program",
    [
        "let g is",
        'let q = "ab"',
        'let q = "a"^[1]',
        "let g is graph unexpected",
        "LET g is graph",
        "let g is graph #",
        "let g is graph <EOF> let h is graph",
        "let g is graph <EOF> <EOF>",
    ],
)
def test_invalid_programs(program):
    tree, is_valid = program_to_tree(program)

    assert not is_valid
    assert tree is None
