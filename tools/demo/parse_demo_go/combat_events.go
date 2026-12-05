package main

import (
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/common"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/events"
)

// KillDetails supplements a kill without adding pitch fields.
type KillDetails struct {
	KillerCallout   string `json:"killer_callout,omitempty"`
	VictimCallout   string `json:"victim_callout,omitempty"`
	AssisterSteamID string `json:"assister_steamid,omitempty"`
}

func killDetails(e events.Kill) KillDetails {
	killer := readEventPlayer(e.Killer)
	victim := readEventPlayer(e.Victim)
	return KillDetails{
		KillerCallout:   killer.Callout,
		VictimCallout:   victim.Callout,
		AssisterSteamID: eventPlayerSteam(e.Assister),
	}
}

// DamageDetails contains optional player state at the damage event tick.
// Pointer fields preserve valid zero coordinates and angles.
type DamageDetails struct {
	AttackerX       *float64 `json:"attacker_x,omitempty"`
	AttackerY       *float64 `json:"attacker_y,omitempty"`
	AttackerZ       *float64 `json:"attacker_z,omitempty"`
	AttackerYaw     *float64 `json:"attacker_yaw,omitempty"`
	AttackerPitch   *float64 `json:"attacker_pitch,omitempty"`
	AttackerCallout string   `json:"attacker_callout,omitempty"`
	VictimX         *float64 `json:"victim_x,omitempty"`
	VictimY         *float64 `json:"victim_y,omitempty"`
	VictimZ         *float64 `json:"victim_z,omitempty"`
	VictimYaw       *float64 `json:"victim_yaw,omitempty"`
	VictimCallout   string   `json:"victim_callout,omitempty"`
}

func damageDetails(attacker, victim *common.Player) DamageDetails {
	a := readEventPlayer(attacker)
	v := readEventPlayer(victim)
	return DamageDetails{
		AttackerX:       a.X,
		AttackerY:       a.Y,
		AttackerZ:       a.Z,
		AttackerYaw:     a.Yaw,
		AttackerPitch:   a.Pitch,
		AttackerCallout: a.Callout,
		VictimX:         v.X,
		VictimY:         v.Y,
		VictimZ:         v.Z,
		VictimYaw:       v.Yaw,
		VictimCallout:   v.Callout,
	}
}

// FiredDetails contains the shooter's optional view angles and callout.
type FiredDetails struct {
	Yaw     *float64 `json:"yaw,omitempty"`
	Pitch   *float64 `json:"pitch,omitempty"`
	Callout string   `json:"callout,omitempty"`
}

func firedDetails(player *common.Player) FiredDetails {
	details := readEventPlayer(player)
	return FiredDetails{
		Yaw:     details.Yaw,
		Pitch:   details.Pitch,
		Callout: details.Callout,
	}
}
