import numpy as np

def calculate_overall_score(lead_time_improvement_days, profit_stability_ratio, risk_score, 
                            speed_weight=0.5, profit_weight=0.5, risk_weight=0.5):
    """
    Calculate the overall recommendation score for a simulated factory assignment.
    
    Parameters:
    - lead_time_improvement_days (float): Current lead time - Simulated lead time
    - profit_stability_ratio (float): Simulated Profit / Current Profit (typically around 0.5 to 1.5)
    - risk_score (float): Calculated risk score of simulated route (0 to 100)
    - speed_weight (float): User preference weight for delivery speed (0.0 to 1.0)
    - profit_weight (float): User preference weight for profitability (0.0 to 1.0)
    - risk_weight (float): User preference weight for risk avoidance (0.0 to 1.0)
    """
    
    # 1. Speed Score: Scale lead time improvement. 
    # E.g., saving 5 days is a 100% improvement, saving 0 or losing time is 0%.
    # Normalize: let's map improvement days to a scale. Assume max reasonable improvement is 7 days.
    speed_score = max(0.0, lead_time_improvement_days / 7.0) * 100.0
    
    # 2. Profit Stability Score: Scale the profit ratio.
    # E.g., ratio of 1.0 (retained 100% profit) -> 100. Capped at 150 for super high profitability.
    profit_stability_score = min(150.0, max(0.0, profit_stability_ratio * 100.0))
    
    # 3. Risk Denominator: risk score is 0 to 100. High risk should decrease overall score.
    # Use risk_weight to control the impact of risk.
    # Risk score component: (risk_weight * (risk_score / 100.0) + epsilon)
    # Epsilon (e.g. 0.1) prevents division by zero and tempers the denominator's effect.
    risk_factor = (risk_weight * (risk_score / 100.0)) + 0.1
    
    numerator = (speed_weight * speed_score) + (profit_weight * profit_stability_score)
    overall_score = numerator / risk_factor
    
    return round(overall_score, 2)
