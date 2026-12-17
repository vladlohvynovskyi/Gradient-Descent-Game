from ursina import *
from ursina.shaders import lit_with_shadows_shader
import math
import torch

import gd

app = Ursina(title='Gradient Descent', size=(1280, 720), development_mode=False)
window.color = color.rgb32(160, 210, 255)

SIZE = gd.SIZE
N = 81  # the terrain is drawn from an N x N grid of heights

START_LR = {'Gradient descent': 0.5, 'Momentum': 0.1, 'AdaGrad': 1.0, 'RMSProp': 0.05, 'Adam': 0.2}
optimizer = 'Gradient descent'
learning_rate = START_LR[optimizer]
running = False
timer = 0
level = None
ball = None
level_entities = []  # removed when a new level is built


def ground_y(x, y):
    return level.height(torch.tensor([float(x), float(y)])).item()


def build_level():
    global level, ball, running, timer
    for e in level_entities:
        destroy(e)
    level_entities.clear()

    level = gd.new_level()
    ball = gd.Ball(level, optimizer)
    running = False
    timer = 0

    # Terrain divides heights by 255 and is 1 unit wide, so scale it to keep heights equal to the loss
    heights = [[ground_y(i * SIZE / (N - 1), j * SIZE / (N - 1)) * 255 / SIZE for j in range(N)] for i in range(N)]
    terrain = Terrain(height_values=heights)

    # Dark green in the holes, light yellow on high ground
    low = min(min(column) for column in heights)
    high = max(max(column) for column in heights)
    terrain.colors = [lerp(color.rgb32(20, 100, 40), color.rgb32(240, 230, 150), (heights[x][z] - low) / (high - low))
                      for z in range(N) for x in range(N)]
    terrain.generate()
    level_entities.append(Entity(model=terrain, scale=SIZE, position=(SIZE / 2, 0, SIZE / 2)))

    # The map's y is Ursina's z
    gx, gy = level.goal
    ground = ground_y(gx, gy)
    level_entities.append(Entity(model='cube', color=color.dark_gray, position=(gx, ground + 1, gy), scale=(0.08, 2, 0.08)))
    level_entities.append(Entity(model='cube', color=color.red, position=(gx + 0.4, ground + 1.75, gy), scale=(0.8, 0.45, 0.04)))


def choose_optimizer(name):
    global optimizer, learning_rate, ball, running, timer
    optimizer = name
    learning_rate = START_LR[name]
    ball = gd.Ball(level, optimizer)  # back to the start with the new optimizer
    running = False
    timer = 0


ball_entity = Entity(model='sphere', color=color.azure, scale=0.7, shader=lit_with_shadows_shader)
info = Text(x=-0.86, y=0.47, color=color.black)
message = Text(origin=(0, 0), y=0.3, scale=2, color=color.black)
controls = Text(x=-0.86, y=-0.36, color=color.black, text=(
    '1-5: optimizer (before starting)\nUP/DOWN: learning rate\nSPACE: start/pause\nR: restart   N: new level'))

camera.position = (SIZE / 2, 29, -16)
camera.rotation_x = 45
camera.fov = 50

build_level()


def update():
    global timer
    x, y = ball.position
    on_map = 0 <= x <= SIZE and 0 <= y <= SIZE
    at_goal = math.dist((x, y), level.goal) < 0.1

    # One optimizer step every 0.2 seconds
    if running and on_map and not at_goal:
        timer += time.dt
        if timer > 0.2:
            timer = 0
            ball.step(learning_rate)

    shown_x, shown_y = clamp(x, 0, SIZE), clamp(y, 0, SIZE)
    ball_entity.position = (shown_x, ground_y(shown_x, shown_y) + 0.35, shown_y)

    info.text = (f'Level: {level.seed}\nOptimizer: {optimizer}\nLearning rate: {learning_rate:.3f}\n'
                 f'Position: ({x:.2f}, {y:.2f})\nLoss: {ground_y(shown_x, shown_y):.3f}\nSteps: {ball.steps}')
    if not on_map:
        message.text = 'Diverged! Learning rate too big (R)'
    elif at_goal:
        message.text = f'Goal in {ball.steps} steps!'
    elif not running and ball.steps == 0:
        message.text = 'Choose an optimizer (1-5), then SPACE'
    else:
        message.text = ''


def input(key):
    global learning_rate, running, timer
    names = list(gd.OPTIMIZERS)
    if key in ('1', '2', '3', '4', '5') and not running and ball.steps == 0:
        choose_optimizer(names[int(key) - 1])
    if key == 'up arrow':
        learning_rate = min(learning_rate * 1.25, 3)
    if key == 'down arrow':
        learning_rate = max(learning_rate / 1.25, 0.01)
    if key == 'space':
        running = not running
    if key == 'r':
        ball.reset()
        running = False
        timer = 0
    if key == 'n':
        build_level()


app.run()
