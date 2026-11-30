# Power and motor thrust

The main reproduction command generates `02_power_and_motor_thrust.pdf`. The upper panel uses the digitized end-to-end PPO power and four motor-thrust traces in `source_data/`. The plotting script recalibrates the digitized PPO thrust values against the source figure's axis ticks.

The lower panel uses hardware run `20261107_103706_257967200`. The ZIP in `raw/` contains the logged timestamp, mode, contact, phase, vertical position, voltage, current, and PWM values used in the calculation, along with the run-specific identified motor model and nominal mass (155.6 g). Other fields and the unrelated run from the original archive are excluded. The cycle metrics CSV contains the stance and takeoff timestamps for hops 37–43.

Electrical power is voltage times current. Normalized thrust is estimated from the four PWM commands, battery voltage, the identified motor characteristics, and the robot's weight. The lower-panel annotations give the mean and sample standard deviation of the five complete lowest-point-to-lowest-point intervals B1–B6. The extra smoothing used for the displayed curves is excluded from those statistics.
