import torch
import numpy as np
from race_env import RaceStrategyEnv
from dqn_agent import DQNAgent
import time
from typing import Dict, List, Tuple


class RealTimeStrategyAdvisor:
    """
    Real-time race strategy advisor for live decision-making
    """
    
    def __init__(self, model_path: str):
        """Initialize the real-time advisor"""
        # Create environment for state normalization
        self.env = RaceStrategyEnv()
        
        # Load trained agent
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n
        
        self.agent = DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim
        )
        
        try:
            self.agent.load(model_path)
            print(f"✓ Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
        
        self.agent.policy_net.eval()
        
        # Action descriptions
        self.action_descriptions = {
            0: "Continue racing (no pit stop)",
            1: "Pit for SOFT tires (fastest, high degradation)",
            2: "Pit for MEDIUM tires (balanced performance)",
            3: "Pit for HARD tires (durable, slower)"
        }
        
        self.tire_names = {0: "Soft", 1: "Medium", 2: "Hard"}
        
    def predict_action(self, race_state: Dict) -> Tuple[int, Dict]:
        """
        Predict optimal action for current race state
        
        Args:
            race_state: Dictionary with keys:
                - current_lap: int
                - tire_age: int (laps on current tires)
                - tire_compound: int (0=soft, 1=medium, 2=hard)
                - fuel_level: float (0-100)
                - weather: int (0=dry, 1=wet)
                - position: float
                - time_gap: float
        
        Returns:
            action: int (0-3)
            analysis: dict with decision analysis
        """
        
        # Convert to state array
        state = np.array([
            race_state['current_lap'],
            race_state['tire_age'],
            race_state['tire_compound'],
            race_state['fuel_level'],
            race_state['weather'],
            race_state['position'],
            race_state['time_gap']
        ], dtype=np.float32)
        
        # Get Q-values for all actions
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.agent.device)
            q_values = self.agent.policy_net(state_tensor).cpu().numpy()[0]
        
        # Select best action
        action = np.argmax(q_values)
        
        # Create analysis
        analysis = {
            'recommended_action': action,
            'action_description': self.action_descriptions[action],
            'q_values': {
                'continue': float(q_values[0]),
                'pit_soft': float(q_values[1]),
                'pit_medium': float(q_values[2]),
                'pit_hard': float(q_values[3])
            },
            'confidence': float(q_values[action] - np.mean(q_values)),
            'current_tire': self.tire_names[race_state['tire_compound']],
            'tire_age': race_state['tire_age'],
            'risk_assessment': self._assess_risk(race_state)
        }
        
        return action, analysis
    
    def _assess_risk(self, race_state: Dict) -> str:
        """Assess current strategy risk level"""
        tire_age = race_state['tire_age']
        weather = race_state['weather']
        tire_compound = race_state['tire_compound']
        
        risk_score = 0
        
        # Tire age risk
        if tire_age > 25:
            risk_score += 3
        elif tire_age > 20:
            risk_score += 2
        elif tire_age > 15:
            risk_score += 1
        
        # Weather mismatch risk
        if weather == 1 and tire_compound != 2:  # Wet but not on appropriate tires
            risk_score += 3
        
        # Fuel risk
        if race_state['fuel_level'] < 10:
            risk_score += 1
        
        if risk_score >= 4:
            return "HIGH RISK - Immediate action recommended"
        elif risk_score >= 2:
            return "MEDIUM RISK - Monitor closely"
        else:
            return "LOW RISK - Stable conditions"
    
    def simulate_race_scenario(self, initial_state: Dict, total_laps: int = 50) -> List[Dict]:
        """
        Simulate entire race with AI recommendations
        
        Args:
            initial_state: Starting race state
            total_laps: Total laps in race
        
        Returns:
            List of decisions for each lap
        """
        print(f"\n{'='*70}")
        print(f"SIMULATING FULL RACE STRATEGY ({total_laps} laps)")
        print(f"{'='*70}\n")
        
        decisions = []
        current_state = initial_state.copy()
        pit_stops = 0
        total_time = 0.0
        
        for lap in range(1, total_laps + 1):
            current_state['current_lap'] = lap
            
            # Get recommendation
            action, analysis = self.predict_action(current_state)
            
            # Calculate estimated lap time (simplified)
            base_time = 90.0 + current_state['tire_age'] * 0.1
            
            if action > 0:  # Pit stop
                pit_stops += 1
                lap_time = base_time + 25.0  # Add pit stop time
                current_state['tire_age'] = 0
                current_state['tire_compound'] = action - 1
                
                print(f"🔧 LAP {lap}: PIT STOP - Changing to {self.tire_names[action-1]} tires")
                print(f"   Estimated lap time: {lap_time:.2f}s")
            else:
                lap_time = base_time
                current_state['tire_age'] += 1
            
            total_time += lap_time
            current_state['fuel_level'] = max(0, 100 - (lap / total_laps) * 100)
            
            # Store decision
            decision_record = {
                'lap': lap,
                'action': action,
                'action_description': analysis['action_description'],
                'tire_compound': self.tire_names[current_state['tire_compound']],
                'tire_age': current_state['tire_age'],
                'lap_time': lap_time,
                'total_time': total_time,
                'risk': analysis['risk_assessment']
            }
            decisions.append(decision_record)
            
            # Print key laps
            if lap % 10 == 0 or action > 0:
                print(f"   Lap {lap}: {self.tire_names[current_state['tire_compound']]} "
                      f"(age: {current_state['tire_age']}), Time: {lap_time:.2f}s")
        
        print(f"\n{'='*70}")
        print(f"RACE SUMMARY:")
        print(f"Total Time: {total_time:.2f}s")
        print(f"Total Pit Stops: {pit_stops}")
        print(f"Average Lap Time: {total_time/total_laps:.2f}s")
        print(f"{'='*70}\n")
        
        return decisions
    
    def get_live_recommendation(self, race_state: Dict, verbose: bool = True) -> Dict:
        """
        Get live recommendation with detailed analysis
        
        Args:
            race_state: Current race state
            verbose: Print detailed output
        
        Returns:
            Full recommendation dictionary
        """
        action, analysis = self.predict_action(race_state)
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"LIVE STRATEGY RECOMMENDATION - LAP {race_state['current_lap']}")
            print(f"{'='*70}")
            print(f"\n📊 CURRENT STATUS:")
            print(f"   Tire: {analysis['current_tire']} (Age: {analysis['tire_age']} laps)")
            print(f"   Fuel: {race_state['fuel_level']:.1f}%")
            print(f"   Weather: {'Wet' if race_state['weather'] == 1 else 'Dry'}")
            print(f"   Position: P{int(race_state['position'])}")
            print(f"   Gap: {race_state['time_gap']:+.2f}s")
            
            print(f"\n🎯 RECOMMENDATION:")
            print(f"   ► {analysis['action_description']}")
            print(f"   Confidence: {analysis['confidence']:.2f}")
            print(f"   Risk Level: {analysis['risk_assessment']}")
            
            print(f"\n📈 Q-VALUES (Decision Scores):")
            for action_name, q_val in analysis['q_values'].items():
                marker = "★" if action_name.replace('_', ' ').upper() in analysis['action_description'].upper() else " "
                print(f"   {marker} {action_name:12s}: {q_val:7.2f}")
            
            print(f"{'='*70}\n")
        
        return {
            'action': action,
            'analysis': analysis,
            'state': race_state
        }


def main():
    """Demo the real-time strategy advisor"""
    
    # Initialize advisor with trained model
    try:
        advisor = RealTimeStrategyAdvisor('./models/best_model.pth')
    except:
        print("⚠ No trained model found. Using checkpoint...")
        advisor = RealTimeStrategyAdvisor('./models/checkpoint_ep200.pth')
    
    print("\n" + "="*70)
    print("RACE STRATEGY AI - REAL-TIME DECISION SUPPORT SYSTEM")
    print("="*70)
    
    # Example 1: Mid-race decision
    print("\n\n🏁 SCENARIO 1: Mid-race on old tires")
    race_state_1 = {
        'current_lap': 25,
        'tire_age': 18,
        'tire_compound': 1,  # Medium
        'fuel_level': 50.0,
        'weather': 0,  # Dry
        'position': 3.0,
        'time_gap': -2.5
    }
    advisor.get_live_recommendation(race_state_1)
    
    # Example 2: Rain incoming
    print("\n\n🌧️ SCENARIO 2: Sudden rain")
    race_state_2 = {
        'current_lap': 30,
        'tire_age': 10,
        'tire_compound': 0,  # Soft
        'fuel_level': 40.0,
        'weather': 1,  # Wet!
        'position': 2.0,
        'time_gap': -5.0
    }
    advisor.get_live_recommendation(race_state_2)
    
    # Example 3: Critical tire degradation
    print("\n\n⚠️ SCENARIO 3: Very old tires")
    race_state_3 = {
        'current_lap': 45,
        'tire_age': 28,
        'tire_compound': 2,  # Hard
        'fuel_level': 10.0,
        'weather': 0,
        'position': 1.0,
        'time_gap': 3.5
    }
    advisor.get_live_recommendation(race_state_3)
    
    # Full race simulation
    print("\n\n" + "="*70)
    print("FULL RACE SIMULATION")
    print("="*70)
    
    initial_state = {
        'current_lap': 0,
        'tire_age': 0,
        'tire_compound': 1,  # Start on Medium
        'fuel_level': 100.0,
        'weather': 0,
        'position': 5.0,
        'time_gap': -8.0
    }
    
    decisions = advisor.simulate_race_scenario(initial_state, total_laps=50)
    
    # Analyze strategy
    pit_laps = [d['lap'] for d in decisions if d['action'] > 0]
    print(f"\n📋 STRATEGY SUMMARY:")
    print(f"   Pit stop laps: {pit_laps}")
    print(f"   Total pit stops: {len(pit_laps)}")
    

if __name__ == "__main__":
    main()