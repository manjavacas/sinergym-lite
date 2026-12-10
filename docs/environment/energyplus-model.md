# EnergyPlus model

This page gives notes on the EnergyPlus model of the environments,
[hp_hf_heating_residential.epJSON](https://github.com/manjavacas/sinergym-lite/blob/main/sinergym_lite/data/buildings/hp_hf_heating_residential.epJSON):
the simulation time step, the heat pump and its performance curves, the water loops, the
buffer tank and the floor heating circuits (including the initial state of the episodes), the
envelope and internal loads, and the warnings reported by EnergyPlus.

**Contents**

- [Time step](#time-step)
- [Heat pump](#heat-pump)
- [Water loops and circuits](#water-loops-and-circuits)
- [Envelope and internal loads](#envelope-and-internal-loads)
- [EnergyPlus warnings](#energyplus-warnings)

## Time step

The simulation step is 30 minutes (`timesteps_per_hour: 2`), the same as the control step;
`building_config={'timesteps_per_hour': N}` changes it. EnergyPlus splits the HVAC
calculation into shorter sub-steps when zone temperatures change quickly, and the HVAC
variables of the observation are those of the last sub-step. Over a heating season, the HVAC
electricity integrated from the observations differs from the EnergyPlus totals by less than
0.1 %.

## Heat pump

12 kW and COP 4.5 at A7/W35 (about 8.2 kW at the -17.8 °C design temperature, for a design heat
load of about 7.6 kW), modulation 25-100 % (on/off cycles below 25 %, see [Water loops and
circuits](#water-loops-and-circuits)), monovalent (no backup heater). The performance curves
(`Heat Pump CapFT`, `Heat Pump EIRFT` and `Heat Pump EIRfPLR`) are fitted to generic data of an
inverter unit (EN 14511 integrated values, defrost included; fit error < 7 %):

| COP | A-20 | A-15 | A-7 | A2 | A7 | A12 |
|---|---|---|---|---|---|---|
| W35 | 2.00 | 2.30 | 2.80 | 3.60 | 4.50 | 5.10 |
| W45 | 1.65 | 1.85 | 2.25 | 2.85 | 3.50 | 3.95 |
| W55 | 1.35 | 1.50 | 1.80 | 2.25 | 2.75 | 3.10 |

Capacity relative to A7/W35 at W35: 0.65, 0.72, 0.84, 0.93, 1.00, 1.06 (x0.96 at W45, x0.92
at W55). Part-load curve: best efficiency at 50-70 % load.

## Water loops and circuits

![Water loops: heat pump, buffer tank, pumps, floor heating circuits and bypass](../images/plant.svg)

- Two loops, designed for 35/30 °C and coupled by a buffer tank: the heat pump loop (charging
  pump, heat pump and tank) and the heating water loop (circulation pump, tank and circuits).
- Buffer tank (`WaterHeater:Stratified` without heater): 200 L, 1.2 m high, 10 nodes, heat
  loss coefficient 1.5 W/K to a technical room at 15 °C (outside the heated zones). The heat
  pump water enters at the top and returns from the bottom; the circuits take their supply
  from the top and return to the bottom. Observed as `buffer_tank_temperature` (mean of the
  nodes) and `buffer_tank_supply_temperature` (top outlet).
- The heat pump keeps its outlet at the supply setpoint (`supply_water_setpoint`). The charging
  pump runs permanently at a constant flow (0.575 L/s, i.e. 12 kW at 5 K; about 16 W), higher
  than the flow of the circuits, so the circuits receive the heat pump water and the cold water
  stays at the bottom. After a setpoint change, the water stored at the top keeps the previous
  temperature until it is drained.
- Short cycling: the heat pump cannot modulate below 25 % of its capacity (about 3 kW), and
  with the rule-based controller the heating load is lower about half of the time (mild
  weather or closed valves). EnergyPlus then runs it in on/off cycles within the step without
  counting the starts; `heat_pump_cycling_ratio` is the fraction of the step with the
  compressor on and
  [`compressor_starts`](../api/sinergym_lite.utils.evaluation.md#compressor_starts) estimates
  the starts from it, with the tank as the water heated by 5 K in each cycle. Over the heating
  season with the rule-based controller, the estimate is about 760 starts with the tank; the
  same estimate without the tank, where the heat pump only heats the 20-40 L of the open
  circuits, gives about 7 000 (more than 3 starts per hour during about 1 200 hours). The
  tank holds 17 L/kW, within the usual 10-20 L/kW for an air-to-water heat pump whose
  circuits can all close.
- Each circuit valve is an on/off availability schedule; an open valve lets the design flow
  through the circuit.
- Initial state: during the EnergyPlus warmup days, an EMS program (`WarmupRadiantThermostat`)
  makes the 5 main circuits follow a room thermostat at 20 °C, so every episode starts with
  the zones close to 20 °C whatever the start date. After the warmup the valves are only
  driven by the actions (the first control step, simulated by `reset`, uses the default
  schedules: valves open, supply water at 35 °C).
- A small permanent circulation (0.05 kg/s, zero load) keeps water from the tank flowing
  through the heating water loop while the circuits are closed, so that the loop can always
  restart (radiant systems do not accept water colder than the slab).
- The bathroom circuits have a local room thermostat (20 °C).

## Envelope and internal loads

- **Ground**: monthly temperatures under the slab from ISO 13370 (4-14 °C).
- **Floor areas and volumes**: the zones use the net (interior) areas and volumes entered in
  the model, which differ from the geometry; EnergyPlus uses the entered values.
- **Windows**: frame and divider conductance 1.84 W/m²K (frame U about 1.4 W/m²K).
- **Infiltration**: constant, about 0.7 air changes per hour in the heated zones (includes the
  minimum ventilation).
- **Window opening**: when a zone is occupied and its air is at 27 °C or more, the occupants
  open the windows (`ZoneVentilation:DesignFlowRate`). Overheating is therefore penalised
  twice: comfort violation and heat lost through the windows.

## EnergyPlus warnings

A simulation ends with 28 warnings and no severe errors:

- time step of 30 minutes: EnergyPlus suggests at least 4 steps per hour; the HVAC sub-steps
  keep the results within 0.1 % (see [Time step](#time-step));
- entered floor areas and volumes different from the geometry;
- zero design cooling load (heating-only system);
- ground temperatures outside 15-25 °C, a range meant for uncorrected default values.
