package main

import (
	"math"
	"strconv"

	"github.com/golang/geo/r3"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/common"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/constants"
	st "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/sendtables"
)

// eventPlayerDetails contains only state actually available on the event's pawn.
// In particular, an unavailable position or angle is different from a valid zero.
type eventPlayerDetails struct {
	X, Y, Z, Yaw, Pitch *float64
	Callout             string
}

func eventPlayerSteam(player *common.Player) string {
	if player == nil || player.SteamID64 == 0 {
		return ""
	}
	return strconv.FormatUint(player.SteamID64, 10)
}

func eventPlayerPawn(player *common.Player) st.Entity {
	if player == nil || player.Entity == nil {
		return nil
	}
	for _, name := range []string{"m_hPawn", "m_hPlayerPawn"} {
		value, ok := player.Entity.PropertyValue(name)
		if !ok {
			return nil
		}
		handle, ok := value.Any.(uint64)
		if !ok || handle == constants.InvalidEntityHandleSource2 {
			return nil
		}
	}
	return player.PlayerPawnEntity()
}

func eventCoordinate(value float64) *float64 {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return nil
	}
	return ptrFloat(math.Round(value*10) / 10)
}

// eventEntityPosition checks the fields used by the Source 2 Position method;
// that method otherwise returns an indistinguishable zero vector on missing data.
func eventEntityPosition(entity st.Entity) (r3.Vector, bool) {
	if entity == nil {
		return r3.Vector{}, false
	}
	for _, axis := range []string{"X", "Y", "Z"} {
		cell, ok := entity.PropertyValue("CBodyComponent.m_cell" + axis)
		if !ok {
			return r3.Vector{}, false
		}
		if _, ok := cell.Any.(uint64); !ok {
			return r3.Vector{}, false
		}
		offset, ok := entity.PropertyValue("CBodyComponent.m_vec" + axis)
		if !ok {
			return r3.Vector{}, false
		}
		if _, ok := offset.Any.(float32); !ok {
			return r3.Vector{}, false
		}
	}
	position := entity.Position()
	if eventCoordinate(position.X) == nil || eventCoordinate(position.Y) == nil || eventCoordinate(position.Z) == nil {
		return r3.Vector{}, false
	}
	return position, true
}

func readEventPlayer(player *common.Player) eventPlayerDetails {
	var details eventPlayerDetails
	pawn := eventPlayerPawn(player)
	if pawn == nil {
		return details
	}
	if position, ok := eventEntityPosition(pawn); ok {
		details.X = eventCoordinate(position.X)
		details.Y = eventCoordinate(position.Y)
		details.Z = eventCoordinate(position.Z)
	}
	if value, ok := pawn.PropertyValue("m_angEyeAngles"); ok {
		var angles []float32
		switch vector := value.Any.(type) {
		case [3]float32:
			angles = vector[:]
		case []float32:
			angles = vector
		}
		if len(angles) >= 3 {
			details.Yaw = eventCoordinate(float64(angles[1]))
			details.Pitch = eventCoordinate(float64(angles[0]))
		}
	}
	if value, ok := pawn.PropertyValue("m_szLastPlaceName"); ok {
		if _, ok := value.Any.(string); ok {
			details.Callout = player.LastPlaceName()
		}
	}
	return details
}
