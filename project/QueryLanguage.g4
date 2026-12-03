grammar QueryLanguage;

prog
    : stmt* EOF_MARKER? EOF
    ;

stmt
    : bind
    | add
    | remove
    | declare
    ;

declare
    : LET VAR IS GRAPH
    ;

bind
    : LET VAR ASSIGN expr
    ;

remove
    : REMOVE (VERTEX | EDGE | VERTICES) expr FROM VAR
    ;

add
    : ADD (VERTEX | EDGE) expr TO VAR
    ;

expr
    : NUM       # NumExpr
    | CHAR      # CharExpr
    | VAR       # VarExpr
    | edge_expr # EdgeExpr
    | set_expr  # SetExpr
    | regexp    # RegexpExpr
    | select    # SelectExpr
    ;

set_expr
    : LBRACKET expr (COMMA expr)* RBRACKET
    ;

edge_expr
    : LPAREN expr COMMA expr COMMA expr RPAREN
    ;

regexp
    : regexp PIPE regexp      # PipeRegexp
    | regexp AMPERSAND regexp # AmpersandRegexp
    | regexp DOT regexp       # DotRegexp
    | regexp CARET range      # CaretRegexp
    | LPAREN regexp RPAREN    # ParentRegexp
    | CHAR                    # CharRegexp
    | VAR                     # VarRegexp
    ;

range
    : LBRACKET NUM DOTDOT NUM? RBRACKET
    ;

select
    : v_filter? v_filter? RETURN VAR (COMMA VAR)?
      WHERE VAR REACHABLE FROM VAR IN VAR BY expr
    ;

v_filter
    : FOR VAR IN expr
    ;

ADD       : 'add' ;
ASSIGN    : '=' ;
BY        : 'by' ;
EDGE      : 'edge' ;
FOR       : 'for' ;
FROM      : 'from' ;
GRAPH     : 'graph' ;
IN        : 'in' ;
IS        : 'is' ;
LET       : 'let' ;
REACHABLE : 'reachable' ;
REMOVE    : 'remove' ;
RETURN    : 'return' ;
TO        : 'to' ;
VERTEX    : 'vertex' ;
VERTICES  : 'vertices' ;
WHERE     : 'where' ;

VAR : [a-z] [a-z0-9]* ;
NUM : '0' | [1-9] [0-9]* ;
CHAR : '"' [a-z] '"' ;

AMPERSAND : '&' ;
CARET     : '^' ;
COMMA     : ',' ;
DOT       : '.' ;
DOTDOT    : '..' ;
LBRACKET  : '[' ;
LPAREN    : '(' ;
PIPE      : '|' ;
RBRACKET  : ']' ;
RPAREN    : ')' ;

WS : [ \t\r\n]+ -> skip ;

EOF_MARKER : '<EOF>' ;
INVALID_CHAR : . ;
