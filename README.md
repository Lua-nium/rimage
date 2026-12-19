# RimAGE (Roblox Image Active Generation Engine)

Local, client-side image generation engine for Roblox built around `EditableImage` and Luau modules.

License: **GNU GPL v3**

## Project Structure

In Roblox Studio, create a folder layout matching this structure:

<img width="192" height="206" alt="obraz" src="https://github.com/user-attachments/assets/8d520a1b-e03a-4d56-b808-154573bf0546" />

Copy the scripts from the repository into their matching modules (for example, `Engine.luau` into `Engine` and `Config.luau` into `Config`).

Warning. **You need to turn on EditableImages in your game. Your account must be 13+ ID-Verified to do it.**

## Usage Example

Create a wrapper / runner script (for example a `LocalScript`) that builds the GUI, creates the `EditableImage` canvas, and runs the engine:

```luau
-- Creates GUI in middle of the screen
-- Services
local AssetService = game:GetService("AssetService")
const RImAGE = require("@self/RImAGE/Engine")
const Config = require("@self/RImAGE/Config")

-- Player
local Players = game:GetService("Players")
local playerGui = Players.LocalPlayer:WaitForChild("PlayerGui")

-- GUI
local screenGui = Instance.new("ScreenGui")
screenGui.Name = "RImAGEGui"
screenGui.ResetOnSpawn = false
screenGui.Parent = playerGui

local imageLabel = Instance.new("ImageLabel")
imageLabel.Size = UDim2.fromOffset(128, 128)
imageLabel.AnchorPoint = Vector2.new(0.5, 0.5)
imageLabel.Position = UDim2.fromScale(0.5, 0.5)
imageLabel.BackgroundTransparency = 1
imageLabel.Parent = screenGui

local uiScale = Instance.new("UIScale")
uiScale.Scale = 3
uiScale.Parent = imageLabel

-- Canvas
local canvas = AssetService:CreateEditableImage({ Size = Vector2.new(128, 128) })
imageLabel.ImageContent = Content.fromObject(canvas)

-- Our engine
const engine = RImAGE.new(
	canvas
)

assert(engine, "missing engine")

-- Generate
engine:generate("avatar", 1, os.clock() / 2, false)
print("Gen done")
