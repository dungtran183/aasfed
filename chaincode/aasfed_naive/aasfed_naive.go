package main

import (
	"encoding/json"
	"fmt"

	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

type SmartContract struct {
	contractapi.Contract
}

type RoundBucket struct {
	Round   int      `json:"round"`
	Updates []string `json:"updates"`
}

func (s *SmartContract) SubmitUpdate(ctx contractapi.TransactionContextInterface, round int, gatewayID string, payloadHash string, metadata string) error {
	if round < 0 {
		return fmt.Errorf("round must be non-negative")
	}
	key := fmt.Sprintf("update_%d", round)
	var bucket RoundBucket

	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return err
	}
	if existing == nil {
		bucket = RoundBucket{Round: round, Updates: []string{}}
	} else if err := json.Unmarshal(existing, &bucket); err != nil {
		return err
	}

	bucket.Updates = append(bucket.Updates, fmt.Sprintf("%s:%s:%s", gatewayID, payloadHash, metadata))
	blob, err := json.Marshal(bucket)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState(key, blob)
}

func (s *SmartContract) TriggerAggregation(ctx contractapi.TransactionContextInterface, round int) (*RoundBucket, error) {
	key := fmt.Sprintf("update_%d", round)
	existing, err := ctx.GetStub().GetState(key)
	if err != nil {
		return nil, err
	}
	if existing == nil {
		return &RoundBucket{Round: round, Updates: []string{}}, nil
	}
	var bucket RoundBucket
	if err := json.Unmarshal(existing, &bucket); err != nil {
		return nil, err
	}
	return &bucket, nil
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
