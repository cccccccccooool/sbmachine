package main

import (
	"fmt"
	"math"

	dem "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/common"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/events"
)

// GrenadeDetails contains the additional S1/S2 grenade event data.
type GrenadeDetails struct {
	ThrowerSteamID string      `json:"thrower_steamid,omitempty"`
	ThrowerCallout string      `json:"thrower_callout,omitempty"`
	ExplodeTick    *int        `json:"explode_tick,omitempty"`
	ExplodeX       *float64    `json:"explode_x,omitempty"`
	ExplodeY       *float64    `json:"explode_y,omitempty"`
	ExplodeZ       *float64    `json:"explode_z,omitempty"`
	BounceCount    *int        `json:"bounce_count,omitempty"`
	Path           [][]float64 `json:"path,omitempty"`
}

// FlashDetails contains the additional S1 flash event data.
type FlashDetails struct {
	VictimX              *float64 `json:"victim_x,omitempty"`
	VictimY              *float64 `json:"victim_y,omitempty"`
	VictimZ              *float64 `json:"victim_z,omitempty"`
	VictimYaw            *float64 `json:"victim_yaw,omitempty"`
	VictimCallout        string   `json:"victim_callout,omitempty"`
	GrenadeStableEventID string   `json:"grenade_stable_event_id,omitempty"`
	PopX                 *float64 `json:"pop_x,omitempty"`
	PopY                 *float64 `json:"pop_y,omitempty"`
	PopZ                 *float64 `json:"pop_z,omitempty"`
}

// registerGrenadeEvents owns projectile, HE explosion, and player-flash handlers.
// The legacy grenade and flash fields are populated exactly as before.
func registerGrenadeEvents(
	p dem.Parser,
	currentRound *int,
	grenadeMap map[int]*GrenadeRecord,
	ordinals map[string]int,
	flashes *[]FlashRecord,
) {
	grenadeByEntityID := make(map[int]*GrenadeRecord)
	projectiles := make(map[int]*common.GrenadeProjectile)
	flashPopByStableID := make(map[string][3]float64)
	flashIndexesByStableID := make(map[string][]int)

	copyPath := func(projectile *common.GrenadeProjectile) [][]float64 {
		if projectile == nil || len(projectile.Trajectory) == 0 {
			return nil
		}
		if _, ok := eventEntityPosition(projectile.Entity); !ok {
			return nil
		}
		path := make([][]float64, 0, len(projectile.Trajectory))
		for _, point := range projectile.Trajectory {
			path = append(path, []float64{
				float64(point.Tick),
				math.Round(point.Position.X*10) / 10,
				math.Round(point.Position.Y*10) / 10,
				math.Round(point.Position.Z*10) / 10,
			})
		}
		return path
	}

	p.RegisterEventHandler(func(e events.GrenadeProjectileThrow) {
		proj := e.Projectile
		if proj == nil {
			return
		}
		tick := p.GameState().IngameTick()
		uniqueID := int(proj.UniqueID())
		entityID := proj.Entity.ID()
		pos := proj.Position()
		throwerDetails := readEventPlayer(proj.Thrower)
		throwerSteamID := eventPlayerSteam(proj.Thrower)
		kind := proj.WeaponInstance.Type.String()
		sameKey := fmt.Sprintf("%d|%d|%s|%s", *currentRound, tick, playerSteam(proj.Thrower), kind)
		ordinals[sameKey]++
		stableID := fmt.Sprintf("%s|%d", sameKey, ordinals[sameKey])
		grenade := &GrenadeRecord{
			EntityID:      fmt.Sprintf("%d", uniqueID),
			StableEventID: stableID,
			RoundNo:       *currentRound,
			Thrower:       playerName(proj.Thrower),
			Type:          kind,
			ThrowTick:     ptrInt(tick),
			ThrowPosX:     ptrFloat(pos.X),
			ThrowPosY:     ptrFloat(pos.Y),
			ThrowPosZ:     ptrFloat(pos.Z),
			GrenadeDetails: GrenadeDetails{
				ThrowerSteamID: throwerSteamID,
				ThrowerCallout: throwerDetails.Callout,
				Path:           copyPath(proj),
			},
		}
		grenadeMap[uniqueID] = grenade
		grenadeByEntityID[entityID] = grenade
		projectiles[entityID] = proj
		grenade.BounceCount = readGrenadeBounceCount(proj)
	})

	p.RegisterEventHandler(func(e events.GrenadeProjectileBounce) {
		if e.Projectile == nil {
			return
		}
		uniqueID := int(e.Projectile.UniqueID())
		if grenade, ok := grenadeMap[uniqueID]; ok {
			if grenade.BounceCount == nil || e.BounceNr > *grenade.BounceCount {
				grenade.BounceCount = ptrInt(e.BounceNr)
			}
			grenade.Path = copyPath(e.Projectile)
		}
	})

	p.RegisterEventHandler(func(e events.HeExplode) {
		grenade, ok := grenadeByEntityID[e.GrenadeEntityID]
		if !ok {
			return
		}
		tick := p.GameState().IngameTick()
		grenade.ExplodeTick = ptrInt(tick)
	})

	// HeExplode supplies the actual explosion tick. Its Position uses zero
	// defaults for absent raw coordinates, so only expose coordinates after
	// the corresponding raw game event confirms all three fields were read.
	p.RegisterEventHandler(func(e events.GenericGameEvent) {
		if e.Name != "hegrenade_detonate" || e.Data["entityid"] == nil {
			return
		}
		grenade, ok := grenadeByEntityID[int(e.Data["entityid"].GetValShort())]
		if !ok || grenade.ExplodeTick == nil {
			return
		}
		for _, axis := range []string{"x", "y", "z"} {
			if e.Data[axis] == nil || e.Data[axis].ValFloat == nil {
				return
			}
		}
		grenade.ExplodeX = eventCoordinate(float64(e.Data["x"].GetValFloat()))
		grenade.ExplodeY = eventCoordinate(float64(e.Data["y"].GetValFloat()))
		grenade.ExplodeZ = eventCoordinate(float64(e.Data["z"].GetValFloat()))
	})

	p.RegisterEventHandler(func(e events.FlashExplode) {
		grenade, ok := grenadeByEntityID[e.GrenadeEntityID]
		if !ok {
			return
		}
		projectile := projectiles[e.GrenadeEntityID]
		if projectile == nil {
			return
		}
		if _, ok := eventEntityPosition(projectile.Entity); !ok {
			return
		}
		stableID := grenade.StableEventID
		pop := [3]float64{
			math.Round(e.Position.X*10) / 10,
			math.Round(e.Position.Y*10) / 10,
			math.Round(e.Position.Z*10) / 10,
		}
		flashPopByStableID[stableID] = pop
		for _, index := range flashIndexesByStableID[stableID] {
			(*flashes)[index].PopX = ptrFloat(pop[0])
			(*flashes)[index].PopY = ptrFloat(pop[1])
			(*flashes)[index].PopZ = ptrFloat(pop[2])
		}
	})

	p.RegisterEventHandler(func(e events.GrenadeProjectileDestroy) {
		proj := e.Projectile
		if proj == nil {
			return
		}
		tick := p.GameState().IngameTick()
		uniqueID := int(proj.UniqueID())
		pos := proj.Position()
		if grenade, ok := grenadeMap[uniqueID]; ok {
			// Keep the legacy destination fields and their original unrounded values.
			grenade.DetTick = ptrInt(tick)
			grenade.DestX = ptrFloat(pos.X)
			grenade.DestY = ptrFloat(pos.Y)
			grenade.DestZ = ptrFloat(pos.Z)
			grenade.Path = copyPath(proj)
			if count := readGrenadeBounceCount(proj); count != nil {
				grenade.BounceCount = count
			}
		}
		delete(grenadeByEntityID, proj.Entity.ID())
		delete(projectiles, proj.Entity.ID())
	})

	// Bounce is dispatched before the library appends its trajectory point.
	// Refresh after all frame updates, including for a deliberately short parse.
	p.RegisterEventHandler(func(events.FrameDone) {
		for _, projectile := range projectiles {
			if grenade := grenadeMap[int(projectile.UniqueID())]; grenade != nil {
				if len(grenade.Path) != len(projectile.Trajectory) {
					grenade.Path = copyPath(projectile)
				}
				if count := readGrenadeBounceCount(projectile); count != nil {
					grenade.BounceCount = count
				}
			}
		}
	})

	p.RegisterEventHandler(func(e events.PlayerFlashed) {
		tick := p.GameState().IngameTick()
		victim := e.Player
		attacker := e.Attacker
		sameTeam := false
		if victim != nil && attacker != nil {
			sameTeam = victim.Team == attacker.Team
		}
		details := readEventPlayer(victim)
		duration := e.FlashDuration().Seconds()
		flash := FlashRecord{
			Tick:          tick,
			RoundNo:       *currentRound,
			Victim:        playerName(victim),
			VictimSteam:   playerSteam(victim),
			Attacker:      playerName(attacker),
			AttackerSteam: playerSteam(attacker),
			DurationS:     math.Round(duration*100) / 100,
			IsTeammate:    sameTeam,
			FlashDetails: FlashDetails{
				VictimX:       details.X,
				VictimY:       details.Y,
				VictimZ:       details.Z,
				VictimYaw:     details.Yaw,
				VictimCallout: details.Callout,
			},
		}
		if e.Projectile != nil {
			uniqueID := int(e.Projectile.UniqueID())
			if grenade, ok := grenadeMap[uniqueID]; ok {
				flash.GrenadeStableEventID = grenade.StableEventID
				if pop, hasPop := flashPopByStableID[grenade.StableEventID]; hasPop {
					flash.PopX, flash.PopY, flash.PopZ = ptrFloat(pop[0]), ptrFloat(pop[1]), ptrFloat(pop[2])
				}
				*flashes = append(*flashes, flash)
				index := len(*flashes) - 1
				flashIndexesByStableID[grenade.StableEventID] = append(flashIndexesByStableID[grenade.StableEventID], index)
				return
			}
		}
		*flashes = append(*flashes, flash)
	})
}

func readGrenadeBounceCount(projectile *common.GrenadeProjectile) *int {
	if projectile == nil || projectile.Entity == nil {
		return nil
	}
	value, ok := projectile.Entity.PropertyValue("m_nBounces")
	if !ok {
		return nil
	}
	count, ok := value.Any.(int32)
	if !ok || count < 0 {
		return nil
	}
	return ptrInt(int(count))
}
