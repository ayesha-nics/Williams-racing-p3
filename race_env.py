import numpy as np
import gym
from gym import spaces
from typing import Tuple, Dict
import random

class RaceStrategyEnv(gym.Env):
    """
    Custom Environment for F1 Race Strategy Optimization
    
    State Space:
    - Current lap
    - Tire age (laps on current tires)
    - Tire compound (soft=0, medium=1, hard=2)
    - Fuel level (0-100%)
    - Weather condition (dry=0, wet=1)
    - Track position (normalized)
    - Time gap to leader
    
    Action Space:
    - 0: Continue (no pit stop)
    - 1: Pit for soft tires
    - 2: Pit for medium tires
    - 3: Pit for hard tires
    """
    
    def __init__(self, total_laps=50):
        super(RaceStrategyEnv, self).__init__()
        
        self.total_laps = total_laps
        self.current_lap = 0
        self.tire_age = 0
        self.tire_compound = 1  # Start with medium
        self.fuel_level = 100.0
        self.weather = 0  # Start dry
        self.position = 1.0
        self.time_gap = 0.0
        self.total_time = 0.0
        self.pit_stops = 0
        self.tire_history = []
        
        # Action space: 0=continue, 1=pit soft, 2=pit medium, 3=pit hard
        self.action_space = spaces.Discrete(4)
        
        # Observation space
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, -100]),
            high=np.array([total_laps, 50, 2, 100, 1, 10, 100]),
            dtype=np.float32
        )
        
        # Tire degradation rates (seconds per lap increase)
        self.tire_deg_rates = {
            0: 0.15,  # Soft: fast but degrades quickly
            1: 0.08,  # Medium: balanced
            2: 0.04   # Hard: slow but durable
        }
        
        # Base lap times (seconds)
        self.base_lap_times = {
            0: 90.0,   # Soft: fastest
            1: 91.5,   # Medium
            2: 93.0    # Hard: slowest
        }
        
        # Pit stop time
        self.pit_stop_time = 25.0
        
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state"""
        self.current_lap = 0
        self.tire_age = 0
        self.tire_compound = 1
        self.fuel_level = 100.0
        self.weather = 0
        self.position = 1.0
        self.time_gap = 0.0
        self.total_time = 0.0
        self.pit_stops = 0
        self.tire_history = [1]
        
        # Random weather changes
        if random.random() < 0.3:
            self.weather = 1
            
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """Get current state representation"""
        return np.array([
            self.current_lap,
            self.tire_age,
            self.tire_compound,
            self.fuel_level,
            self.weather,
            self.position,
            self.time_gap
        ], dtype=np.float32)
    
    def _calculate_lap_time(self) -> float:
        """Calculate lap time based on current conditions"""
        base_time = self.base_lap_times[self.tire_compound]
        
        # Tire degradation effect
        deg_penalty = self.tire_age * self.tire_deg_rates[self.tire_compound]
        
        # Fuel effect (lighter car is faster)
        fuel_bonus = (100 - self.fuel_level) * 0.02
        
        # Weather effect
        if self.weather == 1:  # Wet conditions
            weather_penalty = 8.0
            # Wrong tire compound in wet
            if self.tire_compound != 2:  # Not intermediate/wet
                weather_penalty += 5.0
        else:
            weather_penalty = 0.0
        
        # Tire age penalty (exponential degradation)
        if self.tire_age > 20:
            age_penalty = (self.tire_age - 20) * 0.5
        else:
            age_penalty = 0.0
            
        lap_time = base_time + deg_penalty + weather_penalty + age_penalty - fuel_bonus
        return lap_time
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step in the environment"""
        reward = 0.0
        
        # Process action
        if action == 0:  # Continue
            lap_time = self._calculate_lap_time()
            self.tire_age += 1
            
        else:  # Pit stop (actions 1, 2, 3)
            # Pit stop penalty
            lap_time = self._calculate_lap_time() + self.pit_stop_time
            
            # Change tires
            self.tire_compound = action - 1
            self.tire_age = 0
            self.pit_stops += 1
            self.tire_history.append(self.tire_compound)
            
            # Reward for strategic pit stops
            reward -= 5.0  # Base penalty for pitting
            
            # Penalty for too many pit stops
            if self.pit_stops > 3:
                reward -= 20.0
        
        # Update state
        self.current_lap += 1
        self.total_time += lap_time
        self.fuel_level = max(0, 100 - (self.current_lap / self.total_laps) * 100)
        
        # Random weather changes
        if random.random() < 0.05:
            self.weather = 1 - self.weather
            if self.weather == 1:
                reward -= 2.0  # Penalty for not anticipating rain
        
        # Calculate reward based on lap time
        optimal_lap_time = 90.5
        time_diff = lap_time - optimal_lap_time
        reward -= time_diff * 0.1
        
        # Penalty for very old tires
        if self.tire_age > 25:
            reward -= (self.tire_age - 25) * 0.5
        
        # Bonus for efficient strategy
        if self.tire_age < 20 and action == 0:
            reward += 0.5
        
        # Check if race is done
        done = self.current_lap >= self.total_laps
        
        if done:
            # Final reward based on total race time
            optimal_race_time = optimal_lap_time * self.total_laps
            time_delta = self.total_time - optimal_race_time
            reward -= time_delta * 0.05
            
            # Bonus for completing with reasonable pit stops
            if 1 <= self.pit_stops <= 3:
                reward += 10.0
            
            # Penalty for too many or too few stops
            if self.pit_stops == 0 or self.pit_stops > 4:
                reward -= 30.0
        
        info = {
            'lap_time': lap_time,
            'total_time': self.total_time,
            'pit_stops': self.pit_stops,
            'tire_age': self.tire_age,
            'tire_compound': self.tire_compound
        }
        
        return self._get_state(), reward, done, info
    
    def render(self, mode='human'):
        """Render the current state"""
        tire_names = ['Soft', 'Medium', 'Hard']
        weather_names = ['Dry', 'Wet']
        
        print(f"\n{'='*50}")
        print(f"Lap: {self.current_lap}/{self.total_laps}")
        print(f"Tire: {tire_names[self.tire_compound]} (Age: {self.tire_age} laps)")
        print(f"Fuel: {self.fuel_level:.1f}%")
        print(f"Weather: {weather_names[self.weather]}")
        print(f"Pit Stops: {self.pit_stops}")
        print(f"Total Time: {self.total_time:.2f}s")
        print(f"{'='*50}")