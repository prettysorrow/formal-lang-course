"""Task 11. Graph Query Language"""

from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, ParseTreeWalker
from antlr4.tree.Tree import ParseTreeListener

from project.QueryLanguageLexer import QueryLanguageLexer
from project.QueryLanguageParser import QueryLanguageParser


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    lexer = QueryLanguageLexer(InputStream(program))
    token_stream = CommonTokenStream(lexer)
    token_stream.fill()

    parser = QueryLanguageParser(token_stream)
    tree = parser.prog()

    if parser.getNumberOfSyntaxErrors() != 0:
        return (None, False)

    if parser.getCurrentToken().type != QueryLanguageParser.EOF:
        return (None, False)

    return (tree, True)


def nodes_count(tree: ParserRuleContext) -> int:
    class NodeCounter(ParseTreeListener):
        def __init__(self) -> None:
            self.count = 0

        def enterEveryRule(self, context) -> None:
            self.count += 1

        def visitTerminal(self, node) -> None:
            self.count += 1

        def visitErrorNode(self, node) -> None:
            self.count += 1

    counter = NodeCounter()
    ParseTreeWalker().walk(counter, tree)
    return counter.count


def tree_to_program(tree: ParserRuleContext) -> str:
    class TerminalCollector(ParseTreeListener):
        def __init__(self) -> None:
            self.tokens: list[str] = []

        def visitTerminal(self, node) -> None:
            if node.getSymbol().type != QueryLanguageParser.EOF:
                self.tokens.append(node.getText())

    collector = TerminalCollector()
    ParseTreeWalker().walk(collector, tree)
    return " ".join(collector.tokens)
