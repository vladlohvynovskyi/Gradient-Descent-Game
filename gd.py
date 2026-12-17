import math
import random
import torch

SIZE = 20

# The optimizers the player can choose from
OPTIMIZERS = {
    'Gradient descent': lambda p: torch.optim.SGD([p], lr=0.0),
    'Momentum': lambda p: torch.optim.SGD([p], lr=0.0, momentum=0.9),
    'AdaGrad': lambda p: torch.optim.Adagrad([p], lr=0.0),
    'RMSProp': lambda p: torch.optim.RMSprop([p], lr=0.0),
    'Adam': lambda p: torch.optim.Adam([p], lr=0.0),
}


def well(x, y, cx, cy, depth, width):
    # A round pit centred at (cx, cy); a negative depth makes a hill
    return -depth * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / width)


class Landscape:
    # A random level: a goal pit, 2-5 random pits and hills, and a start point.
    # The same seed always gives the same level.
    def __init__(self, seed):
        self.seed = seed
        rng = random.Random(seed)

        self.goal = (rng.uniform(4, 16), rng.uniform(4, 16))

        self.features = []  # (x, y, depth, width)
        for _ in range(rng.randint(2, 5)):
            fx, fy = rng.uniform(2, 18), rng.uniform(2, 18)
            while math.dist((fx, fy), self.goal) < 5:
                fx, fy = rng.uniform(2, 18), rng.uniform(2, 18)
            depth = rng.choice([rng.uniform(1, 2), rng.uniform(-2, -1)])
            width = rng.uniform(2, 6)
            self.features.append((fx, fy, depth, width))

        self.start = (rng.uniform(1, 19), rng.uniform(1, 19))
        while math.dist(self.start, self.goal) < 10:
            self.start = (rng.uniform(1, 19), rng.uniform(1, 19))

    def height(self, p):
        # The loss the ball minimises
        x, y = p[0], p[1]
        gx, gy = self.goal
        h = 0.01 * ((x - gx) ** 2 + (y - gy) ** 2)  # gentle slope towards the goal
        h = h + well(x, y, gx, gy, depth=3, width=8)  # global minimum
        for fx, fy, depth, width in self.features:
            h = h + well(x, y, fx, fy, depth, width)
        return h + 3


class Ball:
    def __init__(self, landscape, optimizer='Gradient descent'):
        self.landscape = landscape
        self.optimizer_name = optimizer
        self.reset()

    def reset(self):
        # The ball's position is the pair of parameters being optimised.
        # A new optimizer is made each time, so momentum and Adam forget their past steps.
        self.p = torch.tensor(self.landscape.start, requires_grad=True)
        self.optimizer = OPTIMIZERS[self.optimizer_name](self.p)
        self.steps = 0

    def step(self, learning_rate):
        self.optimizer.zero_grad()
        self.landscape.height(self.p).backward()
        self.optimizer.param_groups[0]['lr'] = learning_rate
        self.optimizer.step()
        self.steps += 1

    @property
    def position(self):
        x, y = self.p.tolist()
        return x, y


def goal_is_lowest(landscape):
    goal_height = landscape.height(torch.tensor(landscape.goal)).item()
    for fx, fy, depth, width in landscape.features:
        if landscape.height(torch.tensor([fx, fy])).item() < goal_height + 0.5:
            return False
    return True


def can_be_completed(landscape, learning_rates=(0.1, 0.3, 1, 2)):
    # Plays the level with plain gradient descent at each learning rate
    # and checks whether the ball reaches the goal
    for lr in learning_rates:
        ball = Ball(landscape)
        for _ in range(500):
            before = ball.position
            ball.step(lr)
            x, y = ball.position
            if not (0 <= x <= SIZE and 0 <= y <= SIZE):
                break
            if math.dist(before, (x, y)) < 0.0001:  # stuck in a pit
                break
            if math.dist((x, y), landscape.goal) < 0.1:
                return True
    return False


def new_level():
    while True:
        landscape = Landscape(seed=random.randrange(1_000_000))
        if goal_is_lowest(landscape) and can_be_completed(landscape):
            return landscape
