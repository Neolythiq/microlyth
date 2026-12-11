
def TestSomething(something: str) -> str:
    """Calculates the final price after discount.
    
    Args:
        something (str): A sample parameter.

    Returns:
        str: result of the test.
    """
    return f"Result for {something}: Awesome!"

if __name__ == "__main__":
    from microlyth.src.profiles import AgentProfile

    # You can add test cases or example usage here
    print("MicroAgent module test")
    
    smallAgent = AgentProfile(
        name="TestMicroAgent",
        role="Tester",
        instructions=["Test something", "Test something else"],
        behaviors=["Be proactive", "Be reactive"],
        tools=[TestSomething]
    )

    print(smallAgent.Manifest())
    print(smallAgent.ToolsManifest())