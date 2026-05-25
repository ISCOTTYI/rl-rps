# 2D rock-paper-scissors ready for RL

## Installation

To install dependencies:

```{shell}
python3 -m venv ./venv
pip install -r requirements.txt
```

## Submit for tournament
In the tournament, you may always assume that your agent plays player 0 with
rock/paper/scissors encoding on the board of 1/2/3.

To submit your agent for the tournament, submit a module named `[your teamname].py`
which implements a function `load_model()` that returns an object with your model.
The returned model can be anything but **must** implement a
predict method with signature
    `predict(observation)`
or
    `predict(observation, action_masks=action_mask)`
The predict method shall return two things: (1) an action ID
(i.e. a number between 0 and 4) and (2) anything else. This is the convention
for models in Stable Baselines3.

## Change log
* 27.12.24 -- Changed README.md with submission details.
