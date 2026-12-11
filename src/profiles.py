from abc import ABC, abstractmethod
import json
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping

import xml.etree.ElementTree as ET
from xml.dom import minidom
import re

class AgentProfileBase(ABC):
    @abstractmethod
    def Manifest(self):
        pass

    def Tools(self):
        return self.tools

    def ToolsManifest(self):
        if len(self.tools) == 0:
            return "<tools>No available tools</tools>"
        manifest = ET.Element("tools")
        for toolName in self.tools.keys():
            tool = ET.SubElement(manifest, "tool")
            ET.SubElement(tool, "toolName").text = toolName
            ET.SubElement(tool, "toolDescription").text = self.tools[toolName].__doc__ or ""
        reparsed = minidom.parseString(ET.tostring(manifest))
        return reparsed.toprettyxml(indent="  ")

    def CallTool(self, toolName: str, *args, **kwargs):
        if toolName in self.tools:
            return self.tools[toolName](*args, **kwargs)
        raise ValueError(f"Tool '{toolName}' not found.")

    def __str__(self):
        return self.Manifest()
    
    def __repr__(self):
        return self.Manifest()

class ProxyAgentProfile(AgentProfileBase):
    def __init__(self, name, role, manifest:str, tools: List[Callable] = []):
        self.name = name
        self.role = role
        self.manifest = str(manifest)
        self.tools = {}

        if isinstance(tools, list):
            for tool in tools:
                if not callable(tool):
                    raise ValueError("All tools must be callable.")
                else:
                    self.tools[tool.__name__] = tool
        else:
            self.tools = {}

    def Manifest(self):
        return self.manifest

class AgentProfile(AgentProfileBase):
    def __init__(self, 
                 name:str, 
                 role:str, 
                 instructions:list[str], 
                 behaviors:list[str],
                 tools: List[Callable] = []):
        self.name = name
        self.role = role
        self.instructions = instructions
        self.behaviors = behaviors
        self.tools = {}

        self.XmlManifest = None

        if isinstance(tools, list):
            for tool in tools:
                if not callable(tool):
                    raise ValueError("All tools must be callable.")
                else:
                    self.tools[tool.__name__] = tool
        else:
            self.tools = {}

        self.__build()

    def Manifest(self):
        reparsed = minidom.parseString(ET.tostring(self.XmlManifest))
        return reparsed.toprettyxml(indent="  ")
    
    def __str__(self):
        return self.Manifest()
    
    def __repr__(self):
        return self.Manifest()
    
    def __build(self):
        if self.role is None:
            raise ValueError("Role must be defined for the agent.")
        
        if self.instructions is None:
            raise ValueError("At least one instruction must be provided for the agent.")

        if self.behaviors is None:
            raise ValueError("At least one behavior must be provided for the agent.")

        if not isinstance(self.instructions, list) or len(self.instructions) == 0:
            raise ValueError("Instructions must be a non-empty list of strings.")

        if not isinstance(self.behaviors, list) or len(self.behaviors) == 0:
            raise ValueError("Behaviors must be a non-empty list of strings.")

        manifest = ET.Element("AgentManifest")
        ET.SubElement(manifest, "role").text = self.role

        instructions = ET.SubElement(manifest, "instructions")
        for instruction in self.instructions:
            ET.SubElement(instructions, "instruction").text = instruction

        behaviors = ET.SubElement(manifest, "behaviors")
        for behavior in self.behaviors:
            ET.SubElement(behaviors, "behavior").text = behavior
        
        self.XmlManifest = manifest

class AdvancedAgentProfile(AgentProfile):
    def __init__(self, 
                 name:str, 
                 role:str,
                 persona:str,
                 context:str,
                 instructions:list[str], 
                 behaviors:list[str],
                 outputFormat:str,
                 outputSchema:str,
                 tools: List[Callable] = [],
                 **extraCharacteristics: Any):
        super().__init__(name, role, instructions, behaviors, tools)
        self.persona = persona
        self.context = context
        self.outputFormat = outputFormat
        self.outputSchema = outputSchema
        self.characteristics: Dict[str, Any] = dict(extraCharacteristics)

        self.__BuildAdvanced()

    def Manifest(self):
        reparsed = minidom.parseString(ET.tostring(self.XmlManifest))
        return reparsed.toprettyxml(indent="  ")

    def GetCharacteristic(self, key: str, default: Any = None) -> Any:
        """Retrieves a custom characteristic by name."""
        return self.characteristics.get(key, default)

    def GetCharacteristicsView(self) -> Mapping[str, Any]:
        """Returns a read-only view of custom characteristics."""
        return MappingProxyType(self.characteristics)

    @staticmethod
    def __SanitizeXmlTag(rawTagName: str) -> str:
        """Converts a Python identifier or key into a valid XML tag name."""
        cleanedTag = re.sub(r"[^A-Za-z0-9_-]", "_", str(rawTagName).strip())
        if not cleanedTag or not re.match(r"^[A-Za-z_]", cleanedTag):
            cleanedTag = f"item_{cleanedTag}" if cleanedTag else "item"
        return cleanedTag

    @staticmethod
    def __FormatScalarValue(value: Any) -> str:
        """Converts a non-container value into safe XML text."""
        if value is None:
            return ""
        if isinstance(value, (dict, list, tuple, set)):
            return json.dumps(value)
        return str(value)

    def __AppendCharacteristic(self, parentElement: ET.Element, paramName: str, paramValue: Any) -> None:
        """Appends a characteristic as <paramName>, <paramName_list>, or <paramName_mapping>."""
        baseTag = self.__SanitizeXmlTag(paramName)

        if isinstance(paramValue, (list, tuple, set)):
            listContainer = ET.SubElement(parentElement, f"{baseTag}_list")
            for item in paramValue:
                ET.SubElement(listContainer, baseTag).text = self.__FormatScalarValue(item)
        elif isinstance(paramValue, dict):
            mappingContainer = ET.SubElement(parentElement, f"{baseTag}_mapping")
            for mapKey, mapValue in paramValue.items():
                keyTag = self.__SanitizeXmlTag(mapKey)
                ET.SubElement(mappingContainer, keyTag).text = self.__FormatScalarValue(mapValue)
        else:
            ET.SubElement(parentElement, baseTag).text = self.__FormatScalarValue(paramValue)

    def __BuildAdvanced(self) -> None:
        """Validates required fields and builds the XML manifest including extra characteristics."""
        manifestRoot = ET.Element("AdvancedAgentManifest")
        ET.SubElement(manifestRoot, "role").text = self.role

        if self.persona is not None:
           ET.SubElement(manifestRoot, "persona").text = self.persona

        if self.context is not None:
            ET.SubElement(manifestRoot, "context").text = self.context

        if self.outputFormat is not None:
            ET.SubElement(manifestRoot, "outputFormat").text = self.outputFormat

        if self.outputSchema is not None:
            ET.SubElement(manifestRoot, "outputSchema").text = self.outputSchema

        instructionsElem = ET.SubElement(manifestRoot, "instructions")
        for instructionText in self.instructions:
            ET.SubElement(instructionsElem, "instruction").text = instructionText

        if self.behaviors is not None:
            behaviorsElem = ET.SubElement(manifestRoot, "behaviors")
            for behaviorText in self.behaviors:
                ET.SubElement(behaviorsElem, "behavior").text = behaviorText

        for paramName, paramValue in self.characteristics.items():
            self.__AppendCharacteristic(manifestRoot, paramName, paramValue)

        self.XmlManifest = manifestRoot