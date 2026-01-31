from app import calculate_rainfall

def test_rainfall_calculation():
    """Test the rainfall calculation function with different inputs"""
    print("\n=== RAINFALL CALCULATION TEST ===")
    
    # Test case 1: Moderate temperature and high humidity
    temp1, humidity1 = 25, 80
    rainfall1 = calculate_rainfall(temp1, humidity1)
    print(f"Test 1: Temperature={temp1}°C, Humidity={humidity1}% -> Rainfall={rainfall1}mm")
    
    # Test case 2: Low temperature and moderate humidity
    temp2, humidity2 = 10, 50
    rainfall2 = calculate_rainfall(temp2, humidity2)
    print(f"Test 2: Temperature={temp2}°C, Humidity={humidity2}% -> Rainfall={rainfall2}mm")
    
    # Test case 3: High temperature and low humidity
    temp3, humidity3 = 35, 30
    rainfall3 = calculate_rainfall(temp3, humidity3)
    print(f"Test 3: Temperature={temp3}°C, Humidity={humidity3}% -> Rainfall={rainfall3}mm")
    
    # Test case 4: Optimal conditions
    temp4, humidity4 = 20, 90
    rainfall4 = calculate_rainfall(temp4, humidity4)
    print(f"Test 4: Temperature={temp4}°C, Humidity={humidity4}% -> Rainfall={rainfall4}mm")
    
    print("=== TEST COMPLETED ===\n")

if __name__ == "__main__":
    test_rainfall_calculation() 