/*
 * control.c
 *
 *  Created on: 2026. 12. 30.
 *      Author: kccistc
 */


/* include */
#include "control.h"

#include "../../driver/btn/btn.h"
#include "../../driver/led/led.h"
#include "tim.h"
#include "main.h"

/* define */
#define BLINK_HALF_PERIOD_MS  100U
#define LONG_PRESS_MS  3000U
#define RED_PINS       (GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_2 | GPIO_PIN_3)
#define GREEN_A_PINS   (GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_4)

/* typedef */
typedef enum{
	MODE_AUTO,
	MODE_MANUAL
} control_mode_t;

typedef enum{
	RED,
	GREEN
} signal_color_t;

/* variable declarations */
/* extern htim5 is declared in tim.h */

/* variable definitions */
static led_t modeLed;
static uint32_t lastBlinkAt;
static led_t red;
static led_t greenA;
static led_t greenB;
static button_t blue;
static volatile control_mode_t mode;
static volatile signal_color_t color;
static uint32_t pressedAt;
static uint8_t pressPending;

/* function declarations */
static void signal_set(signal_color_t next);
static void signal_toggle(void);
static void auto_start(void);
static void mode_toggle(void);

/* function definitions */
void control_init(void){
	led_init(&modeLed, GPIOA, GPIO_PIN_5);
	led_init(&red, GPIOC, RED_PINS);
	led_init(&greenA, GPIOA, GREEN_A_PINS);
	led_init(&greenB, GPIOB, GPIO_PIN_0);
	button_init(&blue, GPIOC, GPIO_PIN_13);

	pressPending = 0U;
	signal_set(RED);
	auto_start();
}

void control_task(void){
	button_state_t event = button_getState(&blue);

	if (mode == MODE_MANUAL){
		uint32_t now = HAL_GetTick();
		if (now - lastBlinkAt >= BLINK_HALF_PERIOD_MS){
			lastBlinkAt += BLINK_HALF_PERIOD_MS;
			led_toggle(&modeLed);
		}
	}

	if (event == ACT_PUSH){
		pressedAt = blue.changedAt;
		pressPending = 1U;
	}

	if (!pressPending){
		return;
	}

	// Use the release edge time while the contact settles.
	uint32_t end = (blue.rawState == RELEASED) ? blue.changedAt : HAL_GetTick();
	if (end - pressedAt >= LONG_PRESS_MS){
		pressPending = 0U;
		mode_toggle();
	}
	else if (event == ACT_RELEASE){
		pressPending = 0U;
		if (mode == MODE_MANUAL){
			signal_toggle();
		}
	}
}

void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim){
	if ((htim == &htim5) && (mode == MODE_AUTO)){
		signal_toggle();
	}
}

static void signal_set(signal_color_t next){
	if (next == RED){
		led_off(&greenA);
		led_off(&greenB);
		led_on(&red);
	}
	else{
		led_off(&red);
		led_on(&greenA);
		led_on(&greenB);
	}
	color = next;
}

static void signal_toggle(void){
	signal_set((color == RED) ? GREEN : RED);
}

static void auto_start(void){
	__HAL_TIM_SET_COUNTER(&htim5, 0U);
	__HAL_TIM_CLEAR_FLAG(&htim5, TIM_FLAG_UPDATE);
	mode = MODE_AUTO;
	led_on(&modeLed);
	if (HAL_TIM_Base_Start_IT(&htim5) != HAL_OK){
		Error_Handler();
	}
}

static void mode_toggle(void){
	if (mode == MODE_AUTO){
		mode = MODE_MANUAL;
		lastBlinkAt = HAL_GetTick();
		led_off(&modeLed);
		if (HAL_TIM_Base_Stop_IT(&htim5) != HAL_OK){
			Error_Handler();
		}
	}
	else{
		auto_start();
	}
}
