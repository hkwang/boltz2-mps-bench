#!/bin/bash
echo "power: $(pmset -g ac | awk '/Wattage/{print $3}') $(pmset -g batt | tail -1 | grep -oE '[0-9]+%; [^;]+') powermode=$(pmset -g | awk '/powermode/{print $2}') thermal=$(pmset -g therm 2>/dev/null | grep -o 'CPU_Speed_Limit[^,]*' | head -1)"
