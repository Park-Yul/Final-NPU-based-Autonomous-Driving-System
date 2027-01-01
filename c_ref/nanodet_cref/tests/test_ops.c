/* 손으로 계산할 수 있는 작은 숫자로 함수를 하나씩 확인한다.
 * 반올림과 LeakyReLU 규칙은 NPU 공통조건서 v1.1 4장을 따른다. */
#include <stdio.h>
#include <string.h>
#include "../src/nn.h"

static int pass, fail, todo;

static void check(const char *name, const int8_t *got, const int8_t *want, int n)
{
    if (nn_todo) { printf("[미구현] %s (%s)\n", name, nn_todo); todo++; }
    else if (!memcmp(got, want, (size_t)n)) { printf("[통과]   %s\n", name); pass++; }
    else {
        printf("[실패]   %s\n         나온 값:", name);
        for (int i = 0; i < n; i++) printf(" %d", got[i]);
        printf("\n         정답:   ");
        for (int i = 0; i < n; i++) printf(" %d", want[i]);
        printf("\n");
        fail++;
    }
    nn_todo = 0;
}
#define CHECK(name, got, ...) do { const int8_t want[] = {__VA_ARGS__}; \
    check(name, got, want, (int)sizeof want); } while (0)

static layer_t shape(int k, int s, int p, int ic, int ih, int iw, int oc, int oh, int ow)
{
    layer_t l; memset(&l, 0, sizeof l);
    l.kernel = k; l.stride = s; l.pad = p;
    l.in_c = ic; l.in_h = ih; l.in_w = iw; l.out_c = oc; l.out_h = oh; l.out_w = ow;
    return l;
}

int main(void)
{
    /* 16384 / 2^14 = 1 이라서 값이 그대로 나온다 */
    const uint16_t one[2] = {16384, 16384};
    const uint8_t  s14[2] = {14, 14};
    const int32_t  b0[2]  = {0, 0};
    int8_t out[64];
    layer_t l;

    {   const int8_t in[9] = {1,2,0, 0,1,3, 2,0,1};
        l = shape(3,1,0, 1,3,3, 1,1,1); l.pad_val = -128;
        op_maxpool(&l, in, out); CHECK("maxpool: 최댓값", out, 3);
        const int8_t neg[9] = {-5,-5,-5,-5,-5,-5,-5,-5,-5};
        l = shape(3,2,1, 1,3,3, 1,2,2); l.pad_val = -128;
        op_maxpool(&l, neg, out); CHECK("maxpool: 바깥은 -128", out, -5,-5,-5,-5); }

    {   const int8_t a[4] = {1,2, 3,4}, b[4] = {11,12, 13,14};      /* 2채널, 1x2 */
        l = shape(0,1,0, 4,1,2, 4,1,2);
        op_concat_shuffle(&l, a, b, out);
        CHECK("concat_shuffle: 번갈아 끼우기", out, 1,2, 11,12, 3,4, 13,14); }

    out[0] = requant(5, 16384, 14, ACT_NONE);    out[1] = requant(-5, 16384, 14, ACT_NONE);
    CHECK("requant: 1배", out, 5, -5);
    out[0] = requant(200, 16384, 14, ACT_NONE);  out[1] = requant(-200, 16384, 14, ACT_NONE);
    CHECK("requant: -128~127로 자르기", out, 127, -128);
    out[0] = requant(3000000, 32768, 25, ACT_NONE) ; /* 2929.. -> 127 */
    out[1] = requant(1 << 20, 32768, 29, ACT_NONE);  /* 2^20 * 2^15 / 2^29 = 64 */
    CHECK("requant: 곱셈은 64비트로", out, 127, 64);
    out[0] = requant(9999, 0, 1, ACT_NONE);
    CHECK("requant: m0가 0이면 0", out, 0);
    out[0] = requant(5, 16384, 14, ACT_LEAKY);
    CHECK("requant: LeakyReLU는 양수를 그대로 둠", out, 5);
    out[0] = requant(1000, 20000, 18, ACT_NONE);                 /* 문서 4.1절 예: 76.29 */
    out[1] = requant(3, 16384, 15, ACT_NONE);                    /* 1.5 -> 2 */
    out[2] = requant(-3, 16384, 15, ACT_NONE);                   /* -1.5 -> -1 */
    CHECK("requant: 반올림", out, 76, 2, -1);
    out[0] = requant(-100, 16384, 14, ACT_LEAKY);                /* (-1300 + 64) >> 7 */
    out[1] = requant(-2000, 16384, 14, ACT_LEAKY);               /* 자르기는 LeakyReLU 뒤 */
    CHECK("requant: LeakyReLU 음수", out, -10, -128);

    {   const int8_t in[27] = {1,2,0,0,1,3,2,0,1,  0,0,0,0,1,0,0,0,0,  0,0,0,0,1,0,0,0,0};
        const int8_t w[27]  = {1,0,1,0,1,0,1,0,1,  0,0,0,0,2,0,0,0,0,  0,0,0,0,1,0,0,0,0};
        l = shape(3,1,0, 1,3,3, 1,1,1);
        op_conv(&l, in, w, b0, one, s14, out); CHECK("conv: 3x3 한 채널", out, 5);
        l = shape(3,1,0, 3,3,3, 1,1,1);
        op_conv(&l, in, w, b0, one, s14, out); CHECK("conv: 3채널을 합침 5+2+1", out, 8);
        const int8_t px[3] = {2,5,1}, w2[6] = {1,2,-1, 1,1,1};
        const int32_t b[2] = {0, 10};
        l = shape(1,1,0, 3,1,1, 2,1,1);
        op_conv(&l, px, w2, b, one, s14, out); CHECK("conv: 1x1, 출력 2채널, bias", out, 11, 18); }

    {   int8_t in[15], w[9]; memset(in, 1, 15); memset(w, 1, 9);
        l = shape(3,2,1, 1,3,5, 1,2,3);
        op_conv(&l, in, w, b0, one, s14, out);
        CHECK("conv: stride 2, pad 1, 가로세로 다름", out, 4,6,4, 4,6,4);
        l.pad_val = -2;                       /* 바깥 칸마다 -2 */
        op_conv(&l, in, w, b0, one, s14, out);
        CHECK("conv: 바깥은 pad_val", out, -6,0,-6, -6,0,-6);
        l.pad_val = 0;
        op_dwconv(&l, in, w, b0, one, s14, out);
        CHECK("dwconv: stride 2, pad 1", out, 4,6,4, 4,6,4); }

    {   const int8_t in[2] = {3, 7}, w[2] = {2, 5};
        const int32_t b[2] = {1, -1};
        l = shape(1,1,0, 2,1,1, 2,1,1);
        op_dwconv(&l, in, w, b, one, s14, out); CHECK("dwconv: 채널을 섞지 않음", out, 7, 34); }

    {   int8_t a[16], b4[16]; memset(a, 10, 16);
        const int8_t b[4] = {1,2,3,4};
        for (int i = 0; i < 16; i++) b4[i] = (int8_t)i;
        l = shape(0,1,0, 1,4,4, 1,4,4); l.m1 = l.m2 = 16384; l.s1 = l.s2 = 14;
        l.resize = RESIZE_UP2;
        op_add(&l, a, b, out);
        CHECK("add: 2배로 키워 더하기", out, 11,11,12,12, 11,11,12,12, 13,13,14,14, 13,13,14,14);
        l = shape(0,1,0, 1,2,2, 1,2,2); l.m1 = l.m2 = 16384; l.s1 = l.s2 = 14;
        l.resize = RESIZE_DOWN2;
        op_add(&l, a, b4, out); CHECK("add: 절반으로 줄여 더하기", out, 10,12,18,20);
        const int8_t big[4] = {100,100,-100,-100}; int8_t c[16];
        for (int i = 0; i < 16; i++) c[i] = i < 8 ? 100 : -100;
        op_add(&l, big, c, out); CHECK("add: -128~127로 자르기", out, 127,127,-128,-128);
        const int8_t e[4] = {8,8,8,8}; memset(c, 8, 16); l.s1 = 15;   /* a는 절반, b는 그대로 */
        op_add(&l, e, c, out); CHECK("add: s1과 s2가 다를 때", out, 12,12,12,12);
        l.m1 = 16384; l.s1 = 14; l.m2 = 8192; l.s2 = 14;               /* a는 그대로, b는 절반 */
        op_add(&l, e, c, out); CHECK("add: m1과 m2가 다를 때", out, 12,12,12,12);
        const int8_t e2[4] = {20,20,20,20};
        op_add(&l, e2, c, out); CHECK("add: 배율이 서로 바뀌지 않음", out, 24,24,24,24);
        const int8_t e3[4] = {1,1,1,1}; memset(c, 1, 16); l.m1 = 8192;  /* 0.5 + 0.5 */
        op_add(&l, e3, c, out); CHECK("add: 각각 반올림한 뒤 더함", out, 2,2,2,2); }

    printf("\n통과 %d, 실패 %d, 미구현 %d\n", pass, fail, todo);
    return fail || todo;
}
