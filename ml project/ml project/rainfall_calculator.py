import random
import matplotlib.pyplot as plt
import numpy as np

def calculate_rainfall(temperature, humidity):
    """
    Calculate estimated rainfall in mm based on temperature and humidity.
    
    Parameters:
    - temperature: Temperature in Celsius
    - humidity: Humidity percentage (0-100)
    
    Returns:
    - Estimated rainfall in millimeters
    """
    # Simple formula: rainfall increases with humidity and moderate temperatures
    # Base calculation: humidity * 0.2 gives a base rainfall value
    base_rainfall = humidity * 0.2
    
    # Temperature adjustment factor
    # Optimal temperature range for rainfall is 15-25°C
    if 15 <= temperature <= 25:
        temp_factor = 1.5  # Optimal temperature range
    elif 10 <= temperature < 15 or 25 < temperature <= 30:
        temp_factor = 1.0  # Acceptable temperature range
    else:
        temp_factor = 0.5  # Less favorable temperature range
    
    # Calculate final rainfall
    rainfall = base_rainfall * temp_factor
    
    # Add a small random factor to make it more realistic
    rainfall = rainfall * random.uniform(0.9, 1.1)
    
    # Round to 2 decimal places
    rainfall = round(rainfall, 2)
    
    return rainfall

def generate_rainfall_chart():
    """Generate a 3D chart showing rainfall based on temperature and humidity"""
    # Create temperature and humidity ranges
    temps = np.linspace(0, 40, 41)  # 0°C to 40°C
    humids = np.linspace(0, 100, 101)  # 0% to 100%
    
    # Create a meshgrid
    T, H = np.meshgrid(temps, humids)
    
    # Calculate rainfall for each point
    R = np.zeros_like(T)
    for i in range(len(temps)):
        for j in range(len(humids)):
            R[j, i] = calculate_rainfall(T[j, i], H[j, i])
    
    # Create the 3D plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the surface
    surf = ax.plot_surface(T, H, R, cmap='viridis', edgecolor='none')
    
    # Add labels
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Humidity (%)')
    ax.set_zlabel('Rainfall (mm)')
    ax.set_title('Rainfall Based on Temperature and Humidity')
    
    # Add a color bar
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    
    # Save the chart
    plt.savefig('rainfall_chart.png')
    print("Rainfall chart saved as 'rainfall_chart.png'")
    
    # Show the chart
    plt.show()

def calculate_rainfall_for_range(temperature_range, humidity_range):
    """
    Calculate rainfall for a range of temperature and humidity values
    
    Parameters:
    - temperature_range: Tuple of (min_temp, max_temp)
    - humidity_range: Tuple of (min_humidity, max_humidity)
    
    Returns:
    - Dictionary with rainfall values for different combinations
    """
    results = {}
    
    # Generate a few sample points within the ranges
    temps = np.linspace(temperature_range[0], temperature_range[1], 5)
    humids = np.linspace(humidity_range[0], humidity_range[1], 5)
    
    for temp in temps:
        for humid in humids:
            temp_rounded = round(temp, 1)
            humid_rounded = round(humid, 1)
            rainfall = calculate_rainfall(temp_rounded, humid_rounded)
            results[f"temp_{temp_rounded}_humid_{humid_rounded}"] = rainfall
    
    return results

def main():
    """Main function to run the rainfall calculator"""
    print("\n=== RAINFALL CALCULATOR ===")
    print("This program calculates estimated rainfall based on temperature and humidity.")
    print("Options:")
    print("1. Generate rainfall chart")
    print("2. Calculate rainfall for specific temperature and humidity")
    print("3. Calculate rainfall for a range of values")
    print("4. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-4): ")
        
        if choice == '1':
            generate_rainfall_chart()
        elif choice == '2':
            try:
                temperature = float(input("Enter temperature in Celsius (0-40): "))
                humidity = float(input("Enter humidity percentage (0-100): "))
                
                if not (0 <= temperature <= 40):
                    print("Temperature must be between 0°C and 40°C.")
                    continue
                if not (0 <= humidity <= 100):
                    print("Humidity must be between 0% and 100%.")
                    continue
                
                rainfall = calculate_rainfall(temperature, humidity)
                print(f"\nEstimated rainfall: {rainfall} mm")
            except ValueError:
                print("Invalid input. Please enter valid numbers.")
        elif choice == '3':
            try:
                min_temp = float(input("Enter minimum temperature in Celsius (0-40): "))
                max_temp = float(input("Enter maximum temperature in Celsius (0-40): "))
                min_humid = float(input("Enter minimum humidity percentage (0-100): "))
                max_humid = float(input("Enter maximum humidity percentage (0-100): "))
                
                if not (0 <= min_temp <= max_temp <= 40):
                    print("Temperature range must be between 0°C and 40°C.")
                    continue
                if not (0 <= min_humid <= max_humid <= 100):
                    print("Humidity range must be between 0% and 100%.")
                    continue
                
                results = calculate_rainfall_for_range((min_temp, max_temp), (min_humid, max_humid))
                print("\nRainfall results:")
                for key, value in results.items():
                    print(f"{key}: {value} mm")
            except ValueError:
                print("Invalid input. Please enter valid numbers.")
        elif choice == '4':
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 4.")
    
    print("\nThank you for using the Rainfall Calculator!")

if __name__ == "__main__":
    main() 