package main

import (
	"encoding/json"
	"slices"
	"sort"

	dem "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/common"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/constants"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/events"
	st "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/sendtables"
)

// InventoryRecord is a full inventory snapshot, not a delta. Items uses the
// Equipment.Type.String() names: a known inventory includes "C4" iff held.
// Flashbang is an inventory weapon entry; its actual quantity is FlashCount.
// Nil Items and FlashCount mean unavailable, rather than empty or zero.
type InventoryRecord struct {
	Tick       int      `json:"tick"`
	RoundNo    int      `json:"round_no"`
	SteamID    string   `json:"steamid"`
	Items      []string `json:"items"`
	FlashCount *int     `json:"flash_count,omitempty"`
}

// MarshalJSON omits unknown items but preserves a known empty inventory as [].
// Ordinary slice omitempty would lose that distinction (and C4's absence).
func (r InventoryRecord) MarshalJSON() ([]byte, error) {
	var items *[]string
	if r.Items != nil {
		items = &r.Items
	}
	return json.Marshal(struct {
		Tick       int       `json:"tick"`
		RoundNo    int       `json:"round_no"`
		SteamID    string    `json:"steamid"`
		Items      *[]string `json:"items,omitempty"`
		FlashCount *int      `json:"flash_count,omitempty"`
	}{r.Tick, r.RoundNo, r.SteamID, items, r.FlashCount})
}

// These counters describe emitted rows, not frames or unique players.
type inventoryStats struct {
	InitialRows               int
	ChangeRows                int
	RowsWithUnknownItems      int
	RowsWithUnknownFlashCount int
	RowsWithDoubleFlash       int
	RowsWithC4                int
}

type inventoryCollector struct {
	Rows  []InventoryRecord
	Stats inventoryStats

	active  bool
	roundNo int
	last    map[string]InventoryRecord
}

func registerInventoryEvents(p dem.Parser, currentRound *int) *inventoryCollector {
	c := &inventoryCollector{
		Rows: []InventoryRecord{},
		last: make(map[string]InventoryRecord),
	}
	p.RegisterEventHandler(func(events.RoundStart) {
		c.active = false
		c.last = make(map[string]InventoryRecord)
	})
	p.RegisterEventHandler(func(events.RoundFreezetimeEnd) {
		if currentRound == nil || *currentRound <= 0 {
			return
		}
		// A duplicate freeze-end event must not create a second initial batch.
		if c.active && c.roundNo == *currentRound {
			return
		}
		c.active = true
		c.roundNo = *currentRound
	})
	p.RegisterEventHandler(func(events.FrameDone) {
		if !c.active || currentRound == nil || *currentRound != c.roundNo {
			return
		}
		// Read after the freeze-end frame's entity updates, then every frame.
		// Inventory is not limited to the live span: RoundEnd/Official do not
		// stop post-round drops, pickups or throws. RoundStart resets it.
		c.capture(p)
	})
	return c
}

func (c *inventoryCollector) capture(p dem.Parser) {
	type participant struct {
		steamID string
		player  *common.Player
	}
	players := make([]participant, 0)
	for _, pl := range p.GameState().Participants().Playing() {
		if pl == nil {
			continue
		}
		if steamID := eventPlayerSteam(pl); steamID != "" {
			players = append(players, participant{steamID, pl})
		}
	}
	// Participants and Weapons are map-backed. Keep same-frame row order and
	// item order deterministic, without treating a map iteration as a change.
	sort.Slice(players, func(i, j int) bool {
		if players[i].steamID == players[j].steamID {
			return players[i].player.EntityID < players[j].player.EntityID
		}
		return players[i].steamID < players[j].steamID
	})
	tick := p.GameState().IngameTick()
	seen := make(map[string]bool, len(players))
	for _, pl := range players {
		if seen[pl.steamID] {
			continue
		}
		seen[pl.steamID] = true
		pawn := eventPlayerPawn(pl.player)
		row := InventoryRecord{
			Tick:       tick,
			RoundNo:    c.roundNo,
			SteamID:    pl.steamID,
			Items:      inventoryItems(pl.player, pawn),
			FlashCount: inventoryFlashCount(pawn),
		}
		previous, exists := c.last[pl.steamID]
		if exists && sameInventory(previous, row) {
			continue
		}
		c.Rows = append(c.Rows, row)
		c.last[pl.steamID] = row
		if exists {
			c.Stats.ChangeRows++
		} else {
			c.Stats.InitialRows++
		}
		if row.Items == nil {
			c.Stats.RowsWithUnknownItems++
		} else if slices.Contains(row.Items, common.EqBomb.String()) {
			c.Stats.RowsWithC4++
		}
		if row.FlashCount == nil {
			c.Stats.RowsWithUnknownFlashCount++
		} else if *row.FlashCount == 2 {
			c.Stats.RowsWithDoubleFlash++
		}
	}
}

func inventoryItems(pl *common.Player, pawn st.Entity) []string {
	if pawn == nil || pl.Inventory == nil {
		return nil
	}
	value, ok := pawn.PropertyValue("m_pWeaponServices.m_hMyWeapons")
	if !ok || value.Any == nil {
		return nil
	}
	handles, ok := value.Any.([]any)
	if !ok {
		return nil
	}
	for _, raw := range handles {
		if raw == nil {
			continue
		}
		handle, ok := raw.(uint64)
		if !ok {
			return nil
		}
		entityID := int(handle & constants.EntityHandleIndexMaskSource2)
		if entityID != constants.EntityHandleIndexMaskSource2 && pl.Inventory[entityID] == nil {
			return nil
		}
	}

	items := make([]string, 0, len(pl.Inventory))
	// bindPlayerWeapons in v5.2.0 can retain the invalid handle's EqUnknown
	// placeholder. It is an empty slot, not an unresolved carried weapon.
	emptySlot := pl.Inventory[constants.EntityHandleIndexMaskSource2]
	for _, weapon := range pl.Weapons() {
		if weapon != nil && weapon == emptySlot {
			continue
		}
		// An unresolved real entry could be C4: don't claim a complete list.
		if weapon == nil || weapon.Type == common.EqUnknown || weapon.Type.String() == "" {
			return nil
		}
		items = append(items, weapon.Type.String())
	}
	sort.Strings(items)
	return items
}

func inventoryFlashCount(pawn st.Entity) *int {
	if pawn == nil {
		return nil
	}
	// Same CS2 ammo slot as v5.2.0 FlashbangCount(), but preserve unavailable
	// values instead of its missing-pawn / missing-property fallback of zero.
	value, ok := pawn.PropertyValue("m_pWeaponServices.m_iAmmo.0014")
	if !ok {
		return nil
	}
	ammo, ok := value.Any.(uint64)
	if !ok {
		return nil
	}
	count := int(ammo)
	if count < 0 || uint64(count) != ammo {
		return nil
	}
	return &count
}

func sameInventory(a, b InventoryRecord) bool {
	if (a.Items == nil) != (b.Items == nil) || !slices.Equal(a.Items, b.Items) {
		return false
	}
	if a.FlashCount == nil || b.FlashCount == nil {
		return a.FlashCount == nil && b.FlashCount == nil
	}
	return *a.FlashCount == *b.FlashCount
}
