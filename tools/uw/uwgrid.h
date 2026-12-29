/* uwgrid.h: the polar grid of uw field, uw sheets: z Z0 + 8 i (NZ of them), NT angles, NR radii of 3 voxels about the centre line. PHerc0332's (the published field's) unless
   UW_GRID="Z0 NZ NT NR" says otherwise */
#pragma once
#include <stdio.h>
#include <stdlib.h>
static int GZ0 = 616, GNZ = 973, GNT = 1024, GNR = 601;
static inline int uw_grid(void)
{
    const char *e = getenv("UW_GRID");
    if (!e || !*e) return 1;
    if (sscanf(e, "%d %d %d %d", &GZ0, &GNZ, &GNT, &GNR) == 4 && GNZ > 0 && GNT >= 64 && GNT <= 16384 && GNR > 4 && GNR < 32768) return 1;
    fprintf(stderr, "UW_GRID: \"Z0 NZ NT NR\", not \"%s\"\n", e);
    return 0;
}
