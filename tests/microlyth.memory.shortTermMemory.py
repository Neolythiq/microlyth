from microlyth.src.memory import MemoryAccessMode, MemoryEntry
from microlyth.src.memory import ShortTermMemory

def main() -> None:
    print("Initializing ShortTermMemory with a strict capacity of 3 turns...")
    # Capacity set to 3 to demonstrate sliding window truncation
    shortTermMemory = ShortTermMemory(mode=MemoryAccessMode.READ_WRITE, capacity=3)

    # 1. Store entries
    print("\n[1] Storing conversation turns and tool events...")
    
    shortTermMemory.Store(MemoryEntry(
        content="User asked to analyze monthly sales figures.",
        metadata={"tags": ["user_input", "sales"], "step": 1}
    ))
    
    shortTermMemory.Store(MemoryEntry(
        content="Tool executed: Loaded salesDataFrame successfully with 1,200 rows.",
        metadata={"tags": ["tool_output", "sales"], "step": 2}
    ))

    shortTermMemory.Store(MemoryEntry(
        content="Agent computed average revenue to be $45,200 per district.",
        metadata={"tags": ["agent_thought", "finance"], "step": 3}
    ))

    # Storing a 4th entry will trigger sliding window truncation (dropping the very first entry)
    shortTermMemory.Store(MemoryEntry(
        content="User requested a breakdown grouped by product category.",
        metadata={"tags": ["user_input", "product"], "step": 4}
    ))

    # 2. Retrieve recent entries
    print("\n[2] Retrieving recent entries (limit=2)...")
    recentEntries = shortTermMemory.Retrieve(limit=2)
    for idx, entry in enumerate(recentEntries, 1):
        print(f"  {idx}. Content: {entry.content}")
        print(f"     Metadata: {entry.metadata}")

    # 3. Retrieve using substring keyword search
    print("\n[3] Searching short-term memory for keyword 'breakdown'...")
    searchResult = shortTermMemory.Retrieve(query="breakdown")
    for entry in searchResult:
        print(f"  - Match Found: {entry.content}")

    # 4. Retrieve using exact tag filtering
    print("\n[4] Filtering short-term memory by tag 'sales'...")
    tagResults = shortTermMemory.Retrieve(tagFilter="sales")
    for entry in tagResults:
        print(f"  - Tag Match: {entry.content} | Tags: {entry.metadata['tags']}")


if __name__ == "__main__":
    main()