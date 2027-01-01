/* PC용 실행 파일: 모델과 입력을 읽어 97개 층을 돌리고, 층마다 출력을 파일로 저장한다.
 *
 *   cref model/nanodet.bin input/random.bin golden [--until N] [--hex]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MKDIR(p) mkdir(p, 0755)
#endif
#include "nn.h"

static void die(const char *msg, const char *arg)
{
    fprintf(stderr, "오류: %s %s\n", msg, arg);
    exit(1);
}

static void *read_file(const char *path, uint32_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("파일을 열 수 없음", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    void *buf = malloc(n > 0 ? (size_t)n : 1);
    if (n < 0 || !buf || fread(buf, 1, (size_t)n, f) != (size_t)n) die("파일을 읽을 수 없음", path);
    fclose(f);
    *size = (uint32_t)n;
    return buf;
}

/* 파일은 HWC 순서([세로][가로][채널])로 쓴다. NPU 공통조건서 5장과 같다.
 * bin: 1바이트씩 그대로 / hex: 한 줄에 1바이트, $readmemh 용 */
static void save(const char *dir, const layer_t *l, const int8_t *d, int hex)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%02d_%s.%s", dir, (int)l->idx, l->name, hex ? "hex" : "bin");
    FILE *f = fopen(path, "wb");
    if (!f) die("저장할 수 없음", path);
    for (int y = 0; y < l->out_h; y++)
        for (int x = 0; x < l->out_w; x++)
            for (int c = 0; c < l->out_c; c++) {
                uint8_t v = (uint8_t)d[AT(c, y, x, l->out_h, l->out_w)];
                if (hex) fprintf(f, "%02x\n", v);
                else     fputc(v, f);
            }
    if (ferror(f) | fclose(f)) die("저장 실패", path);
}

int main(int argc, char **argv)
{
    int until = 1 << 30, hex = 0;
    if (argc < 4) {
        fprintf(stderr, "사용법: %s model.bin input.bin 출력폴더 [--until N] [--hex]\n", argv[0]);
        return 1;
    }
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--hex")) hex = 1;
        else if (!strcmp(argv[i], "--until") && i + 1 < argc) until = atoi(argv[++i]);
        else die("모르는 옵션", argv[i]);
    }

    uint32_t msize, isize;
    void   *mbuf  = read_file(argv[1], &msize);
    int8_t *hwc   = read_file(argv[2], &isize);
    model_t m;
    if (nn_load(&m, mbuf, msize)) die("모델 파일 형식이 다름", argv[1]);
    const layer_t *first = &m.layers[0];
    if (isize != (uint32_t)(first->in_c * first->in_h * first->in_w))
        die("입력 크기가 3 x 352 x 480 바이트가 아님", argv[2]);
    int8_t *image = malloc(isize);          /* 파일은 HWC, 계산은 [채널][세로][가로] */
    if (!image) die("메모리 부족", "");
    for (int y = 0, k = 0; y < first->in_h; y++)
        for (int x = 0; x < first->in_w; x++)
            for (int c = 0; c < first->in_c; c++)
                image[AT(c, y, x, first->in_h, first->in_w)] = hwc[k++];
    free(hwc);
    if (MKDIR(argv[3]) && errno != EEXIST) die("폴더를 만들 수 없음", argv[3]);

    int8_t **outs = calloc((size_t)m.n_layers, sizeof *outs);
    if (!outs) die("메모리 부족", "");
    double total = 0;
    int done = 0;
    for (int i = 0; i < m.n_layers && i <= until; i++) {
        const layer_t *l = &m.layers[i];
        int n = l->out_c * l->out_h * l->out_w;
        if (!(outs[i] = calloc((size_t)n, 1))) die("메모리 부족", l->name);

        clock_t t = clock();
        nn_run_layer(&m, i, image, outs);
        double ms = 1000.0 * (double)(clock() - t) / CLOCKS_PER_SEC;
        if (nn_todo) {
            printf("\n%d번 %s 에서 멈춤: %s() 를 아직 구현하지 않음\n", i, l->name, nn_todo);
            break;
        }
        int lo = 127, hi = -128;
        for (int k = 0; k < n; k++) {
            if (outs[i][k] < lo) lo = outs[i][k];
            if (outs[i][k] > hi) hi = outs[i][k];
        }
        save(argv[3], l, outs[i], 0);
        if (hex) save(argv[3], l, outs[i], 1);
        printf("%2d %-16s %3dx%3dx%3d  최소 %4d  최대 %4d  %7.1f ms\n",
               i, l->name, (int)l->out_c, (int)l->out_h, (int)l->out_w, lo, hi, ms);
        total += ms;
        done++;
    }
    printf("\n%d / %d 층 저장, 합계 %.0f ms -> %s\n", done, (int)m.n_layers, total, argv[3]);
    for (int i = 0; i < m.n_layers; i++) free(outs[i]);
    free(outs); free(image); free(mbuf);
    return nn_todo ? 2 : 0;
}
