package main

import (
	"sort"

	dem "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/common"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/events"
)

// RoundBombDetails supplements the existing round bomb ticks and site.
// Only completed plants and defuses supply these details.
type RoundBombDetails struct {
	BombPlanter        string   `json:"bomb_planter,omitempty"`
	BombPlanterSteamID string   `json:"bomb_planter_steamid,omitempty"`
	BombPlantX         *float64 `json:"bomb_plant_x,omitempty"`
	BombPlantY         *float64 `json:"bomb_plant_y,omitempty"`
	BombPlantZ         *float64 `json:"bomb_plant_z,omitempty"`
	BombPlantCallout   string   `json:"bomb_plant_callout,omitempty"`
	BombDefuser        string   `json:"bomb_defuser,omitempty"`
	BombDefuserSteamID string   `json:"bomb_defuser_steamid,omitempty"`
}

type BombEventRecord struct {
	Tick    int      `json:"tick"`
	RoundNo int      `json:"round_no"`
	Event   string   `json:"event"`
	Player  string   `json:"player,omitempty"`
	SteamID string   `json:"steamid,omitempty"`
	X       *float64 `json:"x,omitempty"`
	Y       *float64 `json:"y,omitempty"`
	Z       *float64 `json:"z,omitempty"`
	Callout string   `json:"callout,omitempty"`
}

type bombEventCollector struct {
	Details map[int]RoundBombDetails
	Events  []BombEventRecord
}

func registerBombEvents(p dem.Parser, currentRound *int) *bombEventCollector {
	collector := &bombEventCollector{
		Details: make(map[int]RoundBombDetails),
		Events:  []BombEventRecord{},
	}

	p.RegisterEventHandler(func(e events.BombPlanted) {
		player := readEventPlayer(e.Player)
		details := collector.Details[*currentRound]
		details.BombPlanter = playerName(e.Player)
		details.BombPlanterSteamID = eventPlayerSteam(e.Player)
		details.BombPlantX = player.X
		details.BombPlantY = player.Y
		details.BombPlantZ = player.Z
		details.BombPlantCallout = player.Callout
		collector.Details[*currentRound] = details
	})

	p.RegisterEventHandler(func(e events.BombDefused) {
		details := collector.Details[*currentRound]
		details.BombDefuser = playerName(e.Player)
		details.BombDefuserSteamID = eventPlayerSteam(e.Player)
		collector.Details[*currentRound] = details
	})

	// In v5.2.0 CS2 these events come from CC4 owner updates. They can
	// include initial assignment, death and owner changes near a plant.
	// Preserve the raw events, including round 0; never synthesize a drop
	// from inventory removal, entity destruction or Bomb().Carrier == nil.
	p.RegisterEventHandler(func(e events.BombPickup) {
		collector.recordEvent(p.GameState().IngameTick(), *currentRound, "pickup", e.Player)
	})
	p.RegisterEventHandler(func(e events.BombDropped) {
		collector.recordEvent(p.GameState().IngameTick(), *currentRound, "drop", e.Player)
	})

	return collector
}

func (c *bombEventCollector) recordEvent(tick, roundNo int, kind string, pl *common.Player) {
	player := readEventPlayer(pl)
	record := BombEventRecord{
		Tick:    tick,
		RoundNo: roundNo,
		Event:   kind,
		Player:  playerName(pl),
		SteamID: eventPlayerSteam(pl),
		X:       player.X,
		Y:       player.Y,
		Z:       player.Z,
		Callout: player.Callout,
	}

	// Most events arrive in tick order. Insert late events after all
	// existing events at the same tick to preserve their original order.
	n := len(c.Events)
	if n == 0 || c.Events[n-1].Tick <= tick {
		c.Events = append(c.Events, record)
		return
	}
	i := sort.Search(n, func(i int) bool { return c.Events[i].Tick > tick })
	c.Events = append(c.Events, BombEventRecord{})
	copy(c.Events[i+1:], c.Events[i:n])
	c.Events[i] = record
}
