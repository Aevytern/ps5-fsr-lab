/* ps5-fsr-lab tools/xml_ids.c: print each entry's switch id (/data/ps5-fg-xml-<id>) and name, as the payload computes them.
 * cc -I native/one -o /tmp/xml_ids native/tools/xml_ids.c && /tmp/xml_ids patches/render_res.xml */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xml_patches.h"
int main(int argc, char **argv)
{
    FILE *f = argc > 1 ? fopen(argv[1], "rb") : NULL;
    if (!f)
        return 1;
    static char buf[1 << 20];
    const size_t len = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    size_t pos = 0;
    struct xp_entry e;
    while (xp_next_entry(buf, len, &pos, &e))
        printf("%08x\t%s\n", e.id, e.name);
    return 0;
}
