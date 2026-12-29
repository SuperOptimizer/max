/* stk: a stack of papyrus layers, from the winding surface model's tiles to whole sheets. stk solve | cross | ct | sheets: the heads of the files here. */
#include <stdio.h>
#include <string.h>
int cmd_solve(int, char **), cmd_cross(int, char **), cmd_sheets(int, char **), cmd_ct(int, char **);
int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "solve")) return cmd_solve(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "cross")) return cmd_cross(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "sheets")) return cmd_sheets(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "ct")) return cmd_ct(argc, argv);
    return fprintf(stderr, "stk solve | cross | ct | sheets\n"), 2;
}
