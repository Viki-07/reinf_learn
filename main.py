import pygame
import math
import numpy as np
import sys
import random

# Constants
WIDTH, HEIGHT = 1000, 800
FPS = 60
CELL_SIZE = 50

# Colors
WALL_COLOR = (34, 139, 34)  # Grass acts as wall
PATH_COLOR = (100, 100, 100) # Track
START_COLOR = (0, 0, 255)
FINISH_COLOR = (255, 0, 0)
CAR_COLOR = (200, 0, 0)
RAY_COLOR = (0, 255, 0)

POPULATION_SIZE = 100

# Maze Grid (20x16)
MAZE_LAYOUT = [
    "WWWWWWWWWWWWWWWWWWWW",
    "WS.................W",
    "W.WWWWWWWWWWWWWWWW.W",
    "W.W..............W.W",
    "W.W.WWWWWWWWWWWW.W.W",
    "W.W.W..........W.W.W",
    "W.W.W.WWWWWWWW.W.W.W",
    "W.W.W.W...F..W.W.W.W",
    "W.W.W.WWWWWWWW.W.W.W",
    "W.W.W..........W.W.W",
    "W.W.WWWWWWWWWWWW.W.W",
    "W.W..............W.W",
    "W.WWWWWWWWWWWWWWWW.W",
    "W..................W",
    "WWWWWWWWWWWWWWWWWWWW",
    "WWWWWWWWWWWWWWWWWWWW"
]

GRID_W = len(MAZE_LAYOUT[0])
GRID_H = len(MAZE_LAYOUT)
DISTANCE_MAP = [[9999 for _ in range(GRID_W)] for _ in range(GRID_H)]

START_POS = (0, 0)
FINISH_POS = (0, 0)

# Precompute distances using BFS
for y, row in enumerate(MAZE_LAYOUT):
    for x, char in enumerate(row):
        if char == 'S':
            START_POS = (x * CELL_SIZE + CELL_SIZE // 2, y * CELL_SIZE + CELL_SIZE // 2)
        elif char == 'F':
            FINISH_POS = (x * CELL_SIZE + CELL_SIZE // 2, y * CELL_SIZE + CELL_SIZE // 2)

# BFS calculation
queue = [(FINISH_POS[0] // CELL_SIZE, FINISH_POS[1] // CELL_SIZE, 0)]
DISTANCE_MAP[queue[0][1]][queue[0][0]] = 0

while queue:
    cx, cy, dist = queue.pop(0)
    for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        nx, ny = cx + dx, cy + dy
        if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
            if MAZE_LAYOUT[ny][nx] != 'W' and DISTANCE_MAP[ny][nx] == 9999:
                DISTANCE_MAP[ny][nx] = dist + 1
                queue.append((nx, ny, dist + 1))

def draw_maze(surface):
    surface.fill(WALL_COLOR)
    for y, row in enumerate(MAZE_LAYOUT):
        for x, char in enumerate(row):
            rect = (x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            if char != 'W':
                pygame.draw.rect(surface, PATH_COLOR, rect)
            if char == 'S':
                pygame.draw.circle(surface, START_COLOR, (x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2), CELL_SIZE//3)
            elif char == 'F':
                pygame.draw.circle(surface, FINISH_COLOR, (x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2), CELL_SIZE//3)

class Brain:
    def __init__(self, input_size, hidden_size, output_size):
        # He Init
        self.w1 = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros(hidden_size)
        self.w2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2. / hidden_size)
        self.b2 = np.zeros(hidden_size)
        self.w3 = np.random.randn(hidden_size, output_size) * np.sqrt(2. / hidden_size)
        self.b3 = np.zeros(output_size)
        
    def forward(self, x):
        h1 = np.maximum(0, np.dot(x, self.w1) + self.b1)
        h2 = np.maximum(0, np.dot(h1, self.w2) + self.b2)
        out = np.tanh(np.dot(h2, self.w3) + self.b3)
        return out
        
    def mutate(self, rate=0.2):
        for w in [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]:
            w += np.random.randn(*w.shape) * rate
        
    def clone(self):
        new_brain = Brain(self.w1.shape[0], self.w1.shape[1], self.w3.shape[1])
        new_brain.w1 = self.w1.copy()
        new_brain.b1 = self.b1.copy()
        new_brain.w2 = self.w2.copy()
        new_brain.b2 = self.b2.copy()
        new_brain.w3 = self.w3.copy()
        new_brain.b3 = self.b3.copy()
        return new_brain

class Car:
    def __init__(self, start_pos, brain=None):
        self.x, self.y = start_pos
        self.angle = 90  # Point down
        self.speed = 0
        self.max_speed = 8
        self.sensors = [-90, -45, -20, 0, 20, 45, 90] # More sensors for complex maze
        self.radars = []
        self.alive = True
        
        self.min_dist_to_finish = 9999
        self.ticks_since_progress = 0
        self.reward = 0
        
        if brain:
            self.brain = brain
        else:
            self.brain = Brain(len(self.sensors) + 1, 16, 2)
            
    def update(self, surface):
        if not self.alive:
            return
            
        inputs = [(r[1]/150.0) for r in self.radars] + [self.speed/self.max_speed]
        if len(inputs) < len(self.sensors) + 1:
            inputs = [0.0]*len(self.sensors) + [0.0]
            
        outputs = self.brain.forward(np.array(inputs))
        steering = outputs[0]
        accel = outputs[1]
        
        self.angle += steering * 8
        self.speed += accel * 1.0
        self.speed = max(1, min(self.speed, self.max_speed))
        
        self.x += math.cos(math.radians(self.angle)) * self.speed
        self.y -= math.sin(math.radians(self.angle)) * self.speed
        
        # Fitness tracking
        grid_x = int(self.x // CELL_SIZE)
        grid_y = int(self.y // CELL_SIZE)
        
        if 0 <= grid_x < GRID_W and 0 <= grid_y < GRID_H:
            cell_dist = DISTANCE_MAP[grid_y][grid_x]
            if cell_dist < self.min_dist_to_finish:
                # Big fitness boost for exploring new closer blocks
                self.reward += (self.min_dist_to_finish - cell_dist) * 10
                self.min_dist_to_finish = cell_dist
                self.ticks_since_progress = 0
                
            if cell_dist == 0:
                self.alive = False # Found the finish line!
                self.reward += 10000
                
        self.ticks_since_progress += 1
        if self.ticks_since_progress > 150: # Stuck or hitting dead-end for too long
            self.alive = False
            
        # Radars 
        self.radars.clear()
        for d in self.sensors:
            dist = 0
            angle = self.angle + d
            while dist < 150:
                rx = int(self.x + math.cos(math.radians(angle)) * dist)
                ry = int(self.y - math.sin(math.radians(angle)) * dist)
                if 0 <= rx < WIDTH and 0 <= ry < HEIGHT:
                    color = surface.get_at((rx, ry))
                    if color[:3] == WALL_COLOR:
                        break
                else:
                    break
                dist += 4
            self.radars.append((angle, dist))
            
        # Collision Check
        try:
            current_color = surface.get_at((int(self.x), int(self.y)))
            if current_color[:3] == WALL_COLOR:
                self.alive = False
        except IndexError:
            self.alive = False

    def get_fitness(self):
        return self.reward - (self.min_dist_to_finish * 5) # closer distance to finish -> less penalty

    def draw(self, screen):
        pygame.draw.circle(screen, CAR_COLOR, (int(self.x), int(self.y)), 6)
        ex = int(self.x + math.cos(math.radians(self.angle)) * 10)
        ey = int(self.y - math.sin(math.radians(self.angle)) * 10)
        pygame.draw.line(screen, (0, 0, 0), (int(self.x), int(self.y)), (ex, ey), 2)
        
        if self.alive:
            for angle, dist in self.radars:
                rx = int(self.x + math.cos(math.radians(angle)) * dist)
                ry = int(self.y - math.sin(math.radians(angle)) * dist)
                pygame.draw.line(screen, RAY_COLOR, (int(self.x), int(self.y)), (rx, ry), 1)

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("AI Car - Maze Solver")
    clock = pygame.time.Clock()
    
    track_surface = pygame.Surface((WIDTH, HEIGHT))
    draw_maze(track_surface)
    
    population = [Car(START_POS) for _ in range(POPULATION_SIZE)]
    generation = 1
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        screen.blit(track_surface, (0, 0))
        
        all_dead = True
        for car in population:
            car.update(track_surface)
            if car.alive:
                all_dead = False
            car.draw(screen)
            
        if all_dead:
            population.sort(key=lambda x: x.get_fitness(), reverse=True)
            best_fit = population[0].get_fitness()
            print(f"Gen {generation} completed. Best Fitness: {best_fit:.2f} | Best Distance to Finish (cells): {population[0].min_dist_to_finish}")
            
            new_population = []
            
            # Elites
            elites = POPULATION_SIZE // 10
            for i in range(elites):
                new_population.append(Car(START_POS, population[i].brain.clone()))
                
            parents = population[:POPULATION_SIZE//2]
            while len(new_population) < POPULATION_SIZE:
                p = random.choice(parents)
                child_brain = p.brain.clone()
                child_brain.mutate(rate=0.2)
                new_population.append(Car(START_POS, child_brain))
                
            population = new_population
            generation += 1
            
        font = pygame.font.SysFont(None, 36)
        screen.blit(font.render(f"Generation: {generation}", True, (255, 255, 255)), (20, 20))
        alive_count = sum(1 for c in population if c.alive)
        screen.blit(font.render(f"Alive: {alive_count} / {POPULATION_SIZE}", True, (255, 255, 255)), (20, 60))
        
        if alive_count > 0:
            current_best = min(population, key=lambda x: x.min_dist_to_finish)
            screen.blit(font.render(f"Closest Dist (cells): {current_best.min_dist_to_finish}", True, (255, 255, 255)), (20, 100))
        
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
