# Aurora Thermal Battery Notes

## How the sand bed works

The thermal battery stores energy as heat in a bed of dry silica sand. Resistive
heaters raise sand temperature during surplus generation. Later, air is blown
through ducts in the bed and the recovered heat feeds the outpost hydronic loop.

Typical operating range:

- Idle storage temperature: 180–220°C
- Peak charge temperature: up to 280°C
- Minimum useful discharge temperature: 120°C

## Charge policy

Charge when either condition is true:

- Solar inverter reports surplus above 4 kW for 15 continuous minutes, or
- Wind turbine output exceeds local demand by 2 kW.

## Known failure modes

- **Duct soot buildup** reduces airflow and discharge efficiency.
- **Thermocouple drift** can under-report bed temperature; recalibrate monthly.
- **Fan bearing wear** shows up as rising vibration readings on sensor TB-FAN-03.

## Maintenance reminder

Priya Shah schedules thermocouple calibration on the first Monday of each month.
Mateo Ruiz inspects fan bearings every 500 operating hours.
