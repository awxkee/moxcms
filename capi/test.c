#include <assert.h>
#include <moxcms.h>
#include <stdio.h>
#include <stdlib.h>

static char data[1 << 16];

static size_t
read_file(const char *path)
{
    FILE *file = fopen(path, "rb");
    size_t size = fread(data, 1, sizeof(data), file);
    fclose(file);
    return size;
}

int
main(void)
{
    size_t size = read_file("assets/Display P3.icc");
    assert(!moxcms_profile_new(data, size / 2));
    MoxcmsProfile *p3 = moxcms_profile_new(data, size);
    size = read_file("assets/bt_2020.icc");
    MoxcmsProfile *bt2020 = moxcms_profile_new(data, size);

    MoxcmsTransformOptions *options = moxcms_transform_options_new();
    moxcms_transform_options_set_intent(options, MOXCMS_INTENT_RELATIVE_COLORIMETRIC);
    MoxcmsTransform *transform = moxcms_transform_new(p3, MOXCMS_LAYOUT_RGB,
                                                      bt2020, MOXCMS_LAYOUT_RGB,
                                                      MOXCMS_FORMAT_U16, options);
    moxcms_transform_options_free(options);
    moxcms_profile_free(p3);
    moxcms_profile_free(bt2020);

    const uint16_t red[] = {65535, 0, 0}, expected[] = {58256, 18128, 0};
    uint16_t result[3];
    assert(moxcms_transform_run(transform, red, result, 1));
    for (int i = 0; i < 3; i++)
        assert(abs(result[i] - expected[i]) < 64);

    moxcms_transform_free(transform);
}
