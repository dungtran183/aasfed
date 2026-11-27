// Package main implements the AASFed MVCC-safe model registry chaincode.
//
// The contract realises Algorithm 1 of the manuscript: SubmitUpdate writes
// per-(round, gateway) composite keys so that concurrent submissions never
// collide on Fabric's MVCC validation phase. CloseRound freezes an immutable,
// sorted gateway manifest, and TriggerAggregation consumes that manifest.
// TriggerAggregation then reads only the exact composite keys named by that
// manifest. This uses APIs available in Fabric 2.5 and avoids pretending that
// world state can be queried at an arbitrary historical block height.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"

	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

// SmartContract is the AASFed safe registry contract.
type SmartContract struct {
	contractapi.Contract
}

// UpdateRecord is the per-gateway record committed by SubmitUpdate.
type UpdateRecord struct {
	Round        int    `json:"round"`
	GatewayID    string `json:"gateway_id"`
	PayloadHash  string `json:"payload_hash"`  // SHA-256 of the compressed parameter bytes (h_p)
	MetadataHash string `json:"metadata_hash"` // SHA-256 of the AAS metadata frame (h_m)
	Signature    string `json:"signature"`     // gateway signature over (round, gw, h_p, h_m, ts)
	Timestamp    string `json:"timestamp"`
	TxID         string `json:"tx_id"`
}

// RoundClosure freezes the exact gateway set accepted for a round. Once this
// record exists, SubmitUpdate rejects further updates for that round.
type RoundClosure struct {
	Round      int      `json:"round"`
	GatewayIDs []string `json:"gateway_ids"`
	NumUpdates int      `json:"num_updates"`
	TxID       string   `json:"tx_id"`
}

// GlobalModelRecord is the aggregator-side record committed by TriggerAggregation.
type GlobalModelRecord struct {
	Round       int    `json:"round"`
	GlobalHash  string `json:"global_hash"` // h_g = SHA256 of the concatenated update digests
	ClosureTxID string `json:"closure_tx_id"`
	NumUpdates  int    `json:"num_updates"`
	TxID        string `json:"tx_id"`
}

const (
	updatePrefix  = "upd"
	closurePrefix = "closed"
	globalPrefix  = "global"
)

// SubmitUpdate registers a per-(round, gateway) record.
//
// The contract refuses to overwrite an existing record under the same
// composite key, so a re-submission within the same block window is rejected
// at the chaincode layer rather than at the MVCC validation layer.
func (s *SmartContract) SubmitUpdate(
	ctx contractapi.TransactionContextInterface,
	round int,
	gatewayID string,
	payloadHash string,
	metadataHash string,
	signature string,
	timestamp string,
) error {
	if round < 0 {
		return fmt.Errorf("round must be non-negative")
	}
	if gatewayID == "" {
		return fmt.Errorf("gateway_id is required")
	}
	if payloadHash == "" || metadataHash == "" {
		return fmt.Errorf("payload_hash and metadata_hash are required")
	}
	if signature == "" {
		return fmt.Errorf("signature is required")
	}

	closed, err := ctx.GetStub().GetState(closureKey(round))
	if err != nil {
		return err
	}
	if closed != nil {
		return fmt.Errorf("round=%d is already closed", round)
	}

	key, err := ctx.GetStub().CreateCompositeKey(updatePrefix, []string{strconv.Itoa(round), gatewayID})
	if err != nil {
		return err
	}

	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if existing != nil {
		return fmt.Errorf("update already exists for round=%d gateway=%s", round, gatewayID)
	}

	record := UpdateRecord{
		Round:        round,
		GatewayID:    gatewayID,
		PayloadHash:  payloadHash,
		MetadataHash: metadataHash,
		Signature:    signature,
		Timestamp:    timestamp,
		TxID:         ctx.GetStub().GetTxID(),
	}
	blob, err := json.Marshal(record)
	if err != nil {
		return err
	}
	if err := ctx.GetStub().PutState(key, blob); err != nil {
		return err
	}
	return ctx.GetStub().SetEvent("UpdateRegistered", []byte(fmt.Sprintf(`{"round":%d,"gateway":"%s"}`, round, gatewayID)))
}

// CloseRound freezes the set of gateway updates accepted for a round. The
// range query is used only by this closure transaction; Fabric's phantom-read
// validation makes closure conflict with a concurrent late submission rather
// than silently omitting it.
func (s *SmartContract) CloseRound(
	ctx contractapi.TransactionContextInterface,
	round int,
) (*RoundClosure, error) {
	if round < 0 {
		return nil, fmt.Errorf("round must be non-negative")
	}
	key := closureKey(round)
	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return nil, err
	}
	if existing != nil {
		return nil, fmt.Errorf("round=%d is already closed", round)
	}

	iter, err := ctx.GetStub().GetStateByPartialCompositeKey(updatePrefix, []string{strconv.Itoa(round)})
	if err != nil {
		return nil, err
	}
	defer iter.Close()

	gateways := make([]string, 0)
	for iter.HasNext() {
		item, err := iter.Next()
		if err != nil {
			return nil, err
		}
		var record UpdateRecord
		if err := json.Unmarshal(item.Value, &record); err != nil {
			return nil, err
		}
		gateways = append(gateways, record.GatewayID)
	}
	if len(gateways) == 0 {
		return nil, fmt.Errorf("cannot close empty round=%d", round)
	}
	sort.Strings(gateways)
	closure := &RoundClosure{
		Round: round, GatewayIDs: gateways, NumUpdates: len(gateways), TxID: ctx.GetStub().GetTxID(),
	}
	blob, err := json.Marshal(closure)
	if err != nil {
		return nil, err
	}
	if err := ctx.GetStub().PutState(key, blob); err != nil {
		return nil, err
	}
	if err := ctx.GetStub().SetEvent(
		"RoundClosed",
		[]byte(fmt.Sprintf(`{"round":%d,"updates":%d}`, round, len(gateways))),
	); err != nil {
		return nil, err
	}
	return closure, nil
}

// TriggerAggregation reads the immutable closure manifest and then fetches
// each exact per-gateway composite key. No historical-state or height-pinned
// query is used.
func (s *SmartContract) TriggerAggregation(
	ctx contractapi.TransactionContextInterface,
	round int,
	beta int,
) (*GlobalModelRecord, error) {
	if beta < 0 {
		return nil, fmt.Errorf("beta must be non-negative")
	}
	closureBlob, err := ctx.GetStub().GetState(closureKey(round))
	if err != nil {
		return nil, err
	}
	if closureBlob == nil {
		return nil, fmt.Errorf("round=%d must be closed before aggregation", round)
	}
	var closure RoundClosure
	if err := json.Unmarshal(closureBlob, &closure); err != nil {
		return nil, err
	}

	records := make([]*UpdateRecord, 0, len(closure.GatewayIDs))
	for _, gatewayID := range closure.GatewayIDs {
		key, err := ctx.GetStub().CreateCompositeKey(updatePrefix, []string{strconv.Itoa(round), gatewayID})
		if err != nil {
			return nil, err
		}
		blob, err := ctx.GetStub().GetState(key)
		if err != nil {
			return nil, err
		}
		if blob == nil {
			return nil, fmt.Errorf("closed update missing for round=%d gateway=%s", round, gatewayID)
		}
		var record UpdateRecord
		if err := json.Unmarshal(blob, &record); err != nil {
			return nil, err
		}
		records = append(records, &record)
	}

	kMin := 2*beta + 1
	if len(records) < kMin {
		return nil, fmt.Errorf(
			"insufficient updates for round=%d: have %d, need K_min=%d (=2*beta+1) to satisfy the breakdown bound",
			round, len(records), kMin,
		)
	}

	// Deterministic ordering of the read set, so peers compute identical h_g.
	sort.Slice(records, func(i, j int) bool { return records[i].GatewayID < records[j].GatewayID })

	hash := sha256.New()
	for _, r := range records {
		hash.Write([]byte(r.PayloadHash))
		hash.Write([]byte(r.MetadataHash))
	}
	globalHash := hex.EncodeToString(hash.Sum(nil))

	global := GlobalModelRecord{
		Round: round, GlobalHash: globalHash, ClosureTxID: closure.TxID,
		NumUpdates: len(records), TxID: ctx.GetStub().GetTxID(),
	}
	blob, err := json.Marshal(global)
	if err != nil {
		return nil, err
	}
	if err := ctx.GetStub().PutState(globalKey(round), blob); err != nil {
		return nil, err
	}
	if err := ctx.GetStub().SetEvent(
		"GlobalModelUpdated",
		[]byte(fmt.Sprintf(`{"round":%d,"closure_tx_id":"%s","updates":%d}`, round, closure.TxID, len(records))),
	); err != nil {
		return nil, err
	}
	return &global, nil
}

// TriggerAggregationCompositeOnly is the fair synchronization baseline used
// by the synchronization-baseline experiment. It keeps the same per-(round,gateway) composite
// writes but aggregates directly from a live range query, without CloseRound
// or an immutable manifest. Fabric validates the range query for phantoms, but
// the protocol does not prevent a later update from changing the accepted set
// after this transaction commits. Production AASFed uses TriggerAggregation.
func (s *SmartContract) TriggerAggregationCompositeOnly(
	ctx contractapi.TransactionContextInterface,
	round int,
	beta int,
) (*GlobalModelRecord, error) {
	if beta < 0 {
		return nil, fmt.Errorf("beta must be non-negative")
	}
	iter, err := ctx.GetStub().GetStateByPartialCompositeKey(updatePrefix, []string{strconv.Itoa(round)})
	if err != nil {
		return nil, err
	}
	defer iter.Close()

	records := make([]*UpdateRecord, 0)
	for iter.HasNext() {
		item, err := iter.Next()
		if err != nil {
			return nil, err
		}
		var record UpdateRecord
		if err := json.Unmarshal(item.Value, &record); err != nil {
			return nil, err
		}
		records = append(records, &record)
	}
	kMin := 2*beta + 1
	if len(records) < kMin {
		return nil, fmt.Errorf(
			"insufficient updates for round=%d: have %d, need K_min=%d (=2*beta+1)",
			round, len(records), kMin,
		)
	}
	sort.Slice(records, func(i, j int) bool { return records[i].GatewayID < records[j].GatewayID })
	hash := sha256.New()
	for _, record := range records {
		hash.Write([]byte(record.PayloadHash))
		hash.Write([]byte(record.MetadataHash))
	}
	global := GlobalModelRecord{
		Round: round, GlobalHash: hex.EncodeToString(hash.Sum(nil)), ClosureTxID: "",
		NumUpdates: len(records), TxID: ctx.GetStub().GetTxID(),
	}
	blob, err := json.Marshal(global)
	if err != nil {
		return nil, err
	}
	if err := ctx.GetStub().PutState(globalKey(round), blob); err != nil {
		return nil, err
	}
	if err := ctx.GetStub().SetEvent(
		"GlobalModelUpdatedCompositeOnly",
		[]byte(fmt.Sprintf(`{"round":%d,"updates":%d}`, round, len(records))),
	); err != nil {
		return nil, err
	}
	return &global, nil
}

// QueryClosure returns the immutable manifest for a closed round.
func (s *SmartContract) QueryClosure(ctx contractapi.TransactionContextInterface, round int) (*RoundClosure, error) {
	blob, err := ctx.GetStub().GetState(closureKey(round))
	if err != nil {
		return nil, err
	}
	if blob == nil {
		return nil, fmt.Errorf("round=%d is not closed", round)
	}
	var closure RoundClosure
	if err := json.Unmarshal(blob, &closure); err != nil {
		return nil, err
	}
	return &closure, nil
}

// QueryRound returns the per-gateway updates for a round, deterministically ordered.
func (s *SmartContract) QueryRound(ctx contractapi.TransactionContextInterface, round int) ([]*UpdateRecord, error) {
	iter, err := ctx.GetStub().GetStateByPartialCompositeKey(updatePrefix, []string{strconv.Itoa(round)})
	if err != nil {
		return nil, err
	}
	defer iter.Close()

	records := make([]*UpdateRecord, 0)
	for iter.HasNext() {
		item, err := iter.Next()
		if err != nil {
			return nil, err
		}
		var record UpdateRecord
		if err := json.Unmarshal(item.Value, &record); err != nil {
			return nil, err
		}
		records = append(records, &record)
	}
	sort.Slice(records, func(i, j int) bool { return records[i].GatewayID < records[j].GatewayID })
	return records, nil
}

// QueryGlobal returns the global record committed for `round`, if any.
func (s *SmartContract) QueryGlobal(ctx contractapi.TransactionContextInterface, round int) (*GlobalModelRecord, error) {
	blob, err := ctx.GetStub().GetState(globalKey(round))
	if err != nil {
		return nil, err
	}
	if blob == nil {
		return nil, fmt.Errorf("no global record for round=%d", round)
	}
	var record GlobalModelRecord
	if err := json.Unmarshal(blob, &record); err != nil {
		return nil, err
	}
	return &record, nil
}

func globalKey(round int) string {
	return fmt.Sprintf("%s_%d", globalPrefix, round)
}

func closureKey(round int) string {
	return fmt.Sprintf("%s_%d", closurePrefix, round)
}

func main() {
	chaincode, err := contractapi.NewChaincode(&SmartContract{})
	if err != nil {
		panic(err)
	}
	if err := chaincode.Start(); err != nil {
		panic(err)
	}
}
