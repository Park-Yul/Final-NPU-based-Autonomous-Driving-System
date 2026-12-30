/*
 * button.c
 *
 *  Created on: 2026. 10. 16.
 *      Author: kccistc
 */

// include
#include "btn.h"

// define
#define DEBOUNCE_MS  5U

// variable declarations

// variable definitions

// function declarations

// function definitions
void button_init(button_t *btn, GPIO_TypeDef *GPIOx, uint16_t GPIO_Pin)
{
	btn->GPIOx = GPIOx;
	btn->GPIO_Pin= GPIO_Pin;
	btn->prevState = RELEASED;
	btn->rawState = RELEASED;
	btn->changedAt = HAL_GetTick();
}

button_state_t button_getState(button_t *btn)
{
	int curState = HAL_GPIO_ReadPin(btn->GPIOx, btn->GPIO_Pin);
	uint32_t now = HAL_GetTick();

	if (curState != btn->rawState){
		btn->rawState = curState;
		btn->changedAt = now;
	}

	if ((curState == btn->prevState) || (now - btn->changedAt < DEBOUNCE_MS)){
		return NO_ACT;
	}

	btn->prevState = curState;
	return (curState == PUSHED) ? ACT_PUSH : ACT_RELEASE;
}
